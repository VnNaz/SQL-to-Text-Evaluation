"""Deterministic RU/EN hypotheses; domain vocabulary is optional."""
DEFAULT_VOCAB = {'ru':{'name':'имя','salary':'зарплата','age':'возраст','employees':'сотрудники','department':'отдел','departments':'отделы','department_id':'идентификатор отдела','id':'идентификатор','department_name':'название отдела','clients':'клиенты','city':'город','amount':'сумма','orders':'заказы','status':'статус'},'en':{}}
OPS = {'ru':{'=':'равно','!=':'не равно','>':'больше','>=':'не меньше','<':'меньше','<=':'не больше'},'en':{'=':'equals','!=':'does not equal','>':'is greater than','>=':'is at least','<':'is less than','<=':'is at most'}}
# Explicit business-entity forms, never infer declensions of arbitrary identifiers.
ENTITIES = {'employees':('сотрудниках','employees'),'departments':('отделах','departments'),'clients':('клиентах','clients'),'orders':('заказах','orders')}
AGG = {'ru':{'COUNT':'количество значений, отличных от NULL, в столбце','SUM':'сумма','AVG':'среднее значение','MIN':'минимальное значение','MAX':'максимальное значение'},'en':{'COUNT':'count of non-null values','SUM':'sum','AVG':'average','MIN':'minimum','MAX':'maximum'}}


def verbalize_facts(facts, lang='ru', vocabulary=None):
    if lang not in OPS:
        raise ValueError('Supported languages: ru, en')
    ru = lang == 'ru'
    custom = vocabulary or {}
    words = {**DEFAULT_VOCAB[lang],**custom}
    by_id = {f['id']:f for f in facts}
    def name(s):
        if s in words: return words[s]
        if '.' in s:
            table,col = s.rsplit('.',1)
            return f'{words.get(table,table)}.{words.get(col,col)}'
        return s
    def agg(f):
        if f['function']=='COUNT' and f['column']=='*':
            return 'количество строк' if ru else 'number of rows'
        return f'{AGG[lang][f["function"]]} «{name(f["column"])}»' if ru else f'{AGG[lang][f["function"]]} of "{name(f["column"])}"'
    def condition(f):
        if f['type'] in ('FILTER','HAVING'):
            v = f['value'] if f.get('value_type')!='string' else repr(f['value'])
            subject = agg(f) if f['type']=='HAVING' else name(f['column'])
            return f'{subject} {OPS[lang][f["operator"]]} {v}'
        op = ({'AND':'и','OR':'или'} if ru else {'AND':'and','OR':'or'})[f['operator']]
        return '('+f' {op} '.join(condition(by_id[i]) for i in f['operands'])+')'
    result=[]
    for f in facts:
        kind=f['type']
        if kind=='SELECT':
            c=f['column']
            if c=='*': h='Выбираются все столбцы.' if ru else 'All columns are selected.'
            elif c=='name' and c not in custom: h='Выбираются имена.' if ru else 'The query returns names.'
            elif c=='salary' and c not in custom: h='Выбираются зарплаты.' if ru else 'The query returns salaries.'
            else: h=f'Выбирается столбец «{name(c)}».' if ru else f'The query returns the "{name(c)}" column.'
        elif kind=='SOURCE':
            t=f['table']
            if t in ENTITIES and t not in custom:
                h=f'Запрос выбирает данные о {ENTITIES[t][0]}.' if ru else f'The query retrieves data about {ENTITIES[t][1]}.'
            else: h=f'Данные выбираются из таблицы «{name(t)}».' if ru else f'Data is retrieved from the "{name(t)}" table.'
        elif kind=='FILTER':
            h=f'Запрос содержит условие: {condition(f)}.' if ru else f'The query contains the condition: {condition(f)}.'
        elif kind=='LOGIC':
            # Keep v0.1 logic representation and hypothesis for controlled comparison.
            scope=f.get('scope','WHERE')
            if scope=='HAVING': h=f'Условие отбора групп: {condition(f)}.' if ru else f'The group filter is: {condition(f)}.'
            else: h=f'Запрос содержит условие: {condition(f)}.' if ru else f'The query contains the condition: {condition(f)}.'
        elif kind=='HAVING':
            h=f'Запрос содержит условие отбора групп: {condition(f)}.' if ru else f'The query contains a group filter: {condition(f)}.'
        elif kind=='AGGREGATE':
            h=f'Вычисляется {agg(f)}.' if ru else f'The query computes the {agg(f)}.'
        elif kind=='DISTINCT':
            h='Из результата исключаются повторяющиеся строки.' if ru else 'Duplicate rows are removed from the result.'
        elif kind=='JOIN':
            j=f['join_type']; left=name(f['left']); right=name(f['right'])
            a=name(f['left_table']); b=name(f['table'])
            types_ru={'INNER':'внутреннее соединение (только совпадающие строки)','LEFT':'левое соединение (все строки левой таблицы)','RIGHT':'правое соединение (все строки правой таблицы)','FULL':'полное внешнее соединение (все строки обеих таблиц)'}
            types_en={'INNER':'inner join (only matching rows)','LEFT':'left join (all rows of the left table)','RIGHT':'right join (all rows of the right table)','FULL':'full outer join (all rows of both tables)'}
            h=f'Таблицы «{a}» и «{b}» объединяются: {types_ru[j]}, по равенству {left} и {right}.' if ru else f'The "{a}" and "{b}" tables are combined using a {types_en[j]} on equality of {left} and {right}.'
        elif kind=='GROUP_BY':
            cols=', '.join(name(c) for c in f['columns'])
            h=f'Результаты группируются по следующим столбцам: {cols}.' if ru else f'Results are grouped by the following columns: {cols}.'
        elif kind=='ORDER_BY':
            desc=f['direction']=='DESC'; target=agg(f) if 'function' in f else (f'столбцу «{name(f["column"])}»' if ru else name(f['column']))
            pos=f.get('position')
            suffix=(f' (ключ сортировки №{pos})' if ru else f' (sort key number {pos})') if pos is not None else ''
            h=f'Результаты сортируются по {target} по {"убыванию" if desc else "возрастанию"}{suffix}.' if ru else f'Results are sorted by {target} in {"descending" if desc else "ascending"} order{suffix}.'
        elif kind=='LIMIT':
            h=f'Количество результатов ограничено {f["value"]}.' if ru else f'The number of results is limited to {f["value"]}.'
        elif kind=='OFFSET':
            h=f'Первые {f["value"]} строк результата пропускаются.' if ru else f'The first {f["value"]} result rows are skipped.'
        else:
            raise ValueError(f'Unsupported fact: {kind}')
        result.append(h)
    return result
