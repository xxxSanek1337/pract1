import pandas as pd
from collections import Counter



df = pd.read_csv('students.csv', encoding='utf-8-sig')

df['Timestamp'] = pd.to_datetime(df['Timestamp'], utc=True)

print(f"Загружено строк: {len(df)}")



expected_roles = {
    'Регистрация заявки': 'requester',
    'Проверка заявки': 'specialist',
    'Согласование руководителем': 'manager',
    'Согласование бюджета': 'finance',
    'Исполнение заявки': 'procurement',
    'Проверка договора': 'legal',
    'Доработка заявки': 'requester'
}


all_anomalies = []

task_completed = df[df['EventType'] == 'task_completed'].copy()

for idx, row in task_completed.iterrows():
    activity = row['ActivityName']
    role = row['Role']
    expected = expected_roles.get(activity)

    if expected and role and role != expected:
        all_anomalies.append({
            'ProcessInstanceId': row['ProcessInstanceId'],
            'AnomalyType': 'Несоответствие роли',
            'Explanation': (
                f"Этап '{activity}' выполнен пользователем с ролью '{role}', "
                f"хотя ожидается '{expected}'."
            )
        })


duration_count_before = len(all_anomalies)

for proc_id in df['ProcessInstanceId'].unique():
    proc_events = df[df['ProcessInstanceId'] == proc_id].sort_values('Timestamp')

    # группировка по TaskId (непустые)
    tasks = proc_events[
        proc_events['EventType'].isin(['task_created', 'task_completed'])
        & proc_events['TaskId'].notna()
    ]

    for task_id in tasks['TaskId'].unique():
        task_events = tasks[tasks['TaskId'] == task_id].sort_values('Timestamp')

        if len(task_events) >= 2:
            start = task_events.iloc[0]['Timestamp']
            end = task_events.iloc[-1]['Timestamp']
            duration_hours = (end - start).total_seconds() / 3600

            activity = task_events.iloc[0]['ActivityName']

            if duration_hours > 48:
                all_anomalies.append({
                    'ProcessInstanceId': proc_id,
                    'AnomalyType': 'Аномальная длительность',
                    'Explanation': (
                        f"Этап '{activity}' выполнялся "
                        f"{duration_hours:.1f} часов (норма — до 48 часов)."
                    )
                })


order_count_before = len(all_anomalies)

expected_order = [
    'Регистрация заявки',
    'Проверка заявки',
    'Согласование руководителем',
    'Согласование бюджета',
    'Исполнение заявки',
    'Завершение'
]

for proc_id in df['ProcessInstanceId'].unique():
    proc_events = df[df['ProcessInstanceId'] == proc_id].sort_values('EventIndex')
    
    tasks = proc_events[proc_events['EventType'] == 'task_created']['ActivityName'].tolist()

       filtered = [t for t in tasks if t in expected_order]

    # Проверяем порядок индексов
    indices = [expected_order.index(t) for t in filtered]
    is_sorted = all(indices[i] <= indices[i+1] for i in range(len(indices)-1))

    if not is_sorted and len(filtered) >= 2:
        all_anomalies.append({
            'ProcessInstanceId': proc_id,
            'AnomalyType': 'Нарушение порядка этапов',
            'Explanation': (
                f"Этапы прошли в неправильном порядке: "
                f"{' → '.join(filtered)}."
            )
        })


anomalies_df = pd.DataFrame(all_anomalies)

anomalies_df = anomalies_df.drop_duplicates(
    subset=['ProcessInstanceId', 'AnomalyType']
)

anomalies_df.to_csv(
    'anomalies.csv',
    index=False,
    encoding='utf-8-sig',  # Чтоб в Эксель открывалось нормально
    quoting=1              # кавычки
)



print(f"\nВсего аномалий: {len(anomalies_df)}")

