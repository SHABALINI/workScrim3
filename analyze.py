import pandas as pd
import numpy as np

# 1. Жестко задаем названия колонок, так как в файлах их нет (первая строка - это данные)
users_cols = [
    'id', 'name', 'email', 'password', 'is_verified', 'created_at', 
    'updated_at', 'deleted_at', 'logout_at', 'trial_used_at', 'remna_id', 
    'remna_short_id', 'referrer_user_id', 'referal_balance', 'role', 
    'referral_config_id', 'dashamail_id', 'segment_id', 'ga4_client_id', 
    'is_was_guest', 'beta_tester', 'appmetrica_device_id', 'appmetrica_profile_id'
]

subscribe_cols = [
    'id', 'user_id', 'product_id', 'expired_time', 'created_at', 
    'order_id', 'disabled_at', 'next_product_id', 'pre_payment', 
    'pre_payment_notification', 'next_period_id'
]

transactions_cols = [
    'id', 'order_id', 'amount', 'payment_link', 'status', 
    'raw_response_payment', 'created_at', 'updated_at'
]

advertising_ids_cols = [
    'id', 'created_at'
]

print("Загрузка данных (без заголовков в файле)...")
users = pd.read_csv('users.csv', sep=';', header=None, names=users_cols, low_memory=False)
subscribe = pd.read_csv('subscribe.csv', sep=';', header=None, names=subscribe_cols, low_memory=False)
transactions = pd.read_csv('transactions.csv', sep=';', header=None, names=transactions_cols, low_memory=False)
advertising_ids = pd.read_csv('advertising_ids.csv', sep=';', header=None, names=advertising_ids_cols, low_memory=False)

print("Обработка дат...")
# Приводим к единому формату, убираем часовые пояса для корректного вычитания
users['trial_used_at'] = pd.to_datetime(users['trial_used_at'], utc=True, errors='coerce').dt.tz_localize(None)
transactions['created_at'] = pd.to_datetime(transactions['created_at'], utc=True, errors='coerce').dt.tz_localize(None)
subscribe['created_at'] = pd.to_datetime(subscribe['created_at'], utc=True, errors='coerce').dt.tz_localize(None)

print("Данные загружены успешно")
print(f"Пользователей: {len(users)}")
print(f"Подписок: {len(subscribe)}")
print(f"Транзакций: {len(transactions)}")

print("\nГИПОТЕЗА 1: Мультиаккаунты на одном устройстве (ga4_client_id)")
users_with_device = users.dropna(subset=['ga4_client_id']).copy()
users_with_device['ga4_client_id'] = users_with_device['ga4_client_id'].astype(str)

device_counts = users_with_device.groupby('ga4_client_id').agg(
    user_count=('id', 'nunique'),
    trial_users_count=('trial_used_at', lambda x: x.notna().sum())
).reset_index()

multi_user_devices = device_counts[device_counts['user_count'] > 1]

print(f"Пользователей с известным ga4_client_id: {len(users_with_device)}")
print(f"Уникальных значений ga4_client_id: {len(device_counts)}")
print(f"Значений с несколькими аккаунтами: {len(multi_user_devices)}")

if len(device_counts) > 0:
    print(f"Процент устройств с мультиаккаунтами: {len(multi_user_devices) / len(device_counts) * 100:.2f}%")

if len(multi_user_devices) > 0:
    total_accounts = multi_user_devices['user_count'].sum()
    total_trials = multi_user_devices['trial_users_count'].sum()
    print(f"Всего аккаунтов на таких устройствах: {total_accounts}")
    print(f"Из них активировали триал: {total_trials} ({total_trials / total_accounts * 100:.2f}%)")

print("\nГИПОТЕЗА 2: Время от активации триала до покупки")
# Приводим order_id к строке для надежного объединения
subscribe['order_id'] = subscribe['order_id'].astype(str)
transactions['order_id'] = transactions['order_id'].astype(str)

subscribe_with_trans = subscribe.merge(
    transactions[['order_id', 'status', 'created_at']], 
    on='order_id', 
    how='left',
    suffixes=('_sub', '_trans')
)

successful_trans = subscribe_with_trans[subscribe_with_trans['status'] == 'completed'].copy()

successful_trans = successful_trans.merge(
    users[['id', 'trial_used_at']], 
    left_on='user_id', 
    right_on='id', 
    how='left'
)

users_with_trial = successful_trans[successful_trans['trial_used_at'].notna()].copy()
users_without_trial = successful_trans[successful_trans['trial_used_at'].isna()]

print(f"Всего успешных транзакций (completed): {len(successful_trans)}")
print(f"Транзакций от пользователей с триалом: {len(users_with_trial)}")
print(f"Транзакций от пользователей без триала: {len(users_without_trial)}")

if len(users_with_trial) > 0:
    users_with_trial['days_from_trial_to_payment'] = (
        users_with_trial['created_at_trans'] - users_with_trial['trial_used_at']
    ).dt.days
    
    print("\nСтатистика времени от активации триала до оплаты:")
    print(f"  Среднее дней: {users_with_trial['days_from_trial_to_payment'].mean():.1f}")
    print(f"  Медиана дней: {users_with_trial['days_from_trial_to_payment'].median():.1f}")
    print(f"  Минимум дней: {users_with_trial['days_from_trial_to_payment'].min()}")
    print(f"  Максимум дней: {users_with_trial['days_from_trial_to_payment'].max()}")
    
    print("\nРаспределение покупок по дням после активации триала (топ-7 положительных значений):")
    days_dist = users_with_trial['days_from_trial_to_payment'].value_counts().sort_index()
    positive_days_dist = days_dist[days_dist.index >= 0].head(7)
    
    for days, count in positive_days_dist.items():
        pct = count / len(users_with_trial) * 100
        print(f"  День {int(days)}: {count} покупок ({pct:.1f}%)")
else:
    print("\nНе найдено транзакций от пользователей с триалом.")

print("\nАнализ завершен.")