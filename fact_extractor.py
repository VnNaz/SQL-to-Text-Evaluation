"""Extract facts from a restricted PostgreSQL SELECT subset (v0.2)."""
import re


class UnsupportedSQL(ValueError):
    pass


def extract_facts(sql: str) -> list[dict]:
    import sqlglot
    from sqlglot import exp
    try:
        statements = [s for s in sqlglot.parse(sql, read='postgres') if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsupportedSQL(str(exc)) from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise UnsupportedSQL('Exactly one SELECT is required')
    root = statements[0]
    allowed = {'expressions','from','from_','where','order','limit','offset','distinct','joins','group','having'}

    def check(node, keys):
        for k, v in node.args.items():
            if k not in keys and v:
                raise UnsupportedSQL(f'Unsupported {type(node).__name__} argument: {k}')
    check(root, allowed)
    facts = []
    def add(kind, **fields):
        fact = {'id':f'F{len(facts)+1}', 'type':kind, **fields}
        facts.append(fact)
        return fact['id']

    def ident(node):
        if not isinstance(node, exp.Identifier):
            raise UnsupportedSQL('Expected a simple identifier')
        if '.' in node.name:
            raise UnsupportedSQL('Identifiers containing dots are unsupported')
        return node.name if node.args.get('quoted') else node.name.lower()

    def table_info(node):
        if not isinstance(node, exp.Table):
            raise UnsupportedSQL('Only simple named tables are supported')
        check(node, {'this','alias'})
        name = ident(node.this)
        alias = node.args.get('alias')
        if alias:
            check(alias, {'this'})
        return name, ident(alias.this) if alias else name

    source = root.args.get('from_') or root.args.get('from')
    if not source:
        raise UnsupportedSQL('FROM is required')
    check(source, {'this'})
    base, alias = table_info(source.this)
    tables = {alias:base}
    joins = root.args.get('joins') or []
    if len(joins)>1:
        raise UnsupportedSQL('Only one explicit JOIN is supported in v0.2')
    join_spec = None
    if joins:
        join = joins[0]
        check(join, {'this','on','side','kind'})
        target, target_alias = table_info(join.this)
        if target_alias in tables or target == base:
            raise UnsupportedSQL('Self joins and duplicate table aliases are unsupported')
        tables[target_alias] = target
        side = str(join.args.get('side') or '').upper()
        kind = str(join.args.get('kind') or '').upper()
        if side in ('LEFT','RIGHT','FULL') and kind in ('','OUTER'):
            join_type = side
        elif not side and kind in ('','INNER'):
            join_type = 'INNER'
        else:
            raise UnsupportedSQL('Only INNER, LEFT, RIGHT and FULL equi-JOIN are supported')
        join_spec = (join, target, join_type)

    def column(node):
        if not isinstance(node, exp.Column):
            raise UnsupportedSQL('Expected a simple column')
        check(node, {'this','table'})
        n = ident(node.this)
        qualifier = node.args.get('table')
        if qualifier:
            q = ident(qualifier)
            if q not in tables:
                raise UnsupportedSQL(f'Unknown table qualifier: {q}')
            return f'{tables[q]}.{n}'
        if joins:
            raise UnsupportedSQL('Qualify columns in JOIN queries (no schema resolution)')
        return n

    def star(node):
        if not isinstance(node, exp.Star):
            return False
        check(node, set())
        return True

    aggregates = {exp.Count:'COUNT',exp.Sum:'SUM',exp.Avg:'AVG',exp.Min:'MIN',exp.Max:'MAX'}
    def aggregate(node):
        if type(node) not in aggregates:
            raise UnsupportedSQL('Only COUNT, SUM, AVG, MIN, MAX are supported')
        check(node, {'this','expressions','big_int'})
        if node.args.get('expressions'):
            raise UnsupportedSQL('Only one aggregate argument is supported')
        argument = node.this
        func = aggregates[type(node)]
        if star(argument):
            if func != 'COUNT':
                raise UnsupportedSQL('Only COUNT(*) is supported')
            col = '*'
        else:
            col = column(argument)
        return {'function':func,'column':col}

    projection_aliases = set()
    for item in root.expressions:
        alias_name = None
        if isinstance(item, exp.Alias):
            check(item, {'this','alias'})
            alias_name = ident(item.args['alias'])
            if alias_name in projection_aliases:
                raise UnsupportedSQL('Duplicate projection alias')
            projection_aliases.add(alias_name)
            item = item.this
        extra = {'alias':alias_name} if alias_name is not None else {}
        if type(item) in aggregates:
            add('AGGREGATE', **aggregate(item), **extra)
        elif star(item):
            if extra:
                raise UnsupportedSQL('Star with alias is unsupported')
            add('SELECT', column='*')
        else:
            add('SELECT', column=column(item), **extra)
    add('SOURCE', table=base)
    if join_spec:
        join,target,join_type = join_spec
        on = join.args.get('on')
        while isinstance(on, exp.Paren):
            on = on.this
        if not isinstance(on, exp.EQ):
            raise UnsupportedSQL('JOIN ON must be one column equality')
        left,right = column(on.this),column(on.expression)
        if {left.rsplit('.',1)[0],right.rsplit('.',1)[0]} != {base,target}:
            raise UnsupportedSQL('JOIN must compare one column from each table')
        add('JOIN', table=target, left_table=base, join_type=join_type, left=left,right=right,operator='=')
    distinct = root.args.get('distinct')
    if distinct:
        check(distinct, set())
        add('DISTINCT')

    def literal(node):
        if isinstance(node, exp.Literal):
            return node.this, 'string' if node.is_string else 'number'
        if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
            return '-'+node.this.this,'number'
        raise UnsupportedSQL('Only numeric and string literals are supported')
    comparisons = {exp.EQ:'=',exp.NEQ:'!=',exp.GT:'>',exp.GTE:'>=',exp.LT:'<',exp.LTE:'<='}
    def predicate(node, scope='WHERE'):
        if isinstance(node, exp.Paren):
            return predicate(node.this,scope)
        if isinstance(node,(exp.And,exp.Or)):
            left,right = predicate(node.this,scope),predicate(node.expression,scope)
            return add('LOGIC',operator='AND' if isinstance(node,exp.And) else 'OR',operands=[left,right],**({'scope':scope} if scope!='WHERE' else {}))
        if type(node) not in comparisons:
            raise UnsupportedSQL(f'Unsupported predicate: {type(node).__name__}')
        val,kind = literal(node.expression)
        fields = {'operator':comparisons[type(node)],'value':val,'value_type':kind}
        if scope == 'HAVING':
            return add('HAVING',**aggregate(node.this),**fields)
        return add('FILTER',column=column(node.this),**fields)
    where = root.args.get('where')
    if where:
        check(where, {'this'})
        predicate(where.this)
    group = root.args.get('group')
    if group:
        check(group, {'expressions'})
        cols = [column(item) for item in group.expressions]
        if not cols or any(c in projection_aliases for c in cols):
            raise UnsupportedSQL('GROUP BY requires source columns, not projection aliases')
        add('GROUP_BY',columns=cols)
    having = root.args.get('having')
    if having:
        check(having, {'this'})
        predicate(having.this,'HAVING')
    order = root.args.get('order')
    if order:
        check(order, {'expressions'})
        if re.search(r'\bNULLS\s+(FIRST|LAST)\b',sql,re.I):
            raise UnsupportedSQL('Explicit NULLS ordering is unsupported')
        for i,item in enumerate(order.expressions,1):
            check(item, {'this','desc','nulls_first'})
            if type(item.this) in aggregates:
                fields = aggregate(item.this)
            else:
                c = column(item.this)
                if c in projection_aliases:
                    raise UnsupportedSQL('ORDER BY projection aliases are unsupported; use the expression')
                fields = {'column':c}
            if len(order.expressions)>1:
                fields['position'] = i
            add('ORDER_BY',**fields,direction='DESC' if item.args.get('desc') else 'ASC')
    for key, cls in [('limit',exp.Limit),('offset',exp.Offset)]:
        clause = root.args.get(key)
        if clause:
            if not isinstance(clause,cls):
                raise UnsupportedSQL(f'Only integer {key.upper()} is supported')
            check(clause, {'expression'})
            value = clause.expression
            if not isinstance(value,exp.Literal) or value.is_string or not str(value.this).isdigit():
                raise UnsupportedSQL(f'Only non-negative integer {key.upper()} is supported')
            add(key.upper(),value=int(value.this))
    return facts
