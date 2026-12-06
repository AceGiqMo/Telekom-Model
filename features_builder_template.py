# @title Задание 1. Загрузка данных и формирование целевой переменной

print("="*60)
print("ЗАДАНИЕ 1. ЗАГРУЗКА ДАННЫХ И ФОРМИРОВАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ")
print("="*60)

DATA_PATH = '/content/'

# ============================================================
# Загрузка CDR (все 87 дней, с пропуском повреждённых файлов)
# ============================================================
cdr_files = sorted(glob.glob(os.path.join(DATA_PATH, 'raw', 'cdr', 'dt=*', 'cdr.csv')))

df_list = []
broken_files = []

for f in cdr_files:
    try:
        df_part = pd.read_csv(f)
        df_list.append(df_part)
    except (UnicodeDecodeError, pd.errors.ParserError):
        broken_files.append(f)

df_cdr = pd.concat(df_list, ignore_index=True)

print(f"CDR загружено: {len(df_cdr):,} записей")
print(f"Успешно загружено файлов: {len(df_list)} из {len(cdr_files)}")
if broken_files:
    print(f"Пропущено повреждённых файлов: {len(broken_files)}")
    for bf in broken_files:
        print(f"  - {bf}")
print()

# ============================================================
# Очистка CDR
# ============================================================
df_clean = df_cdr.copy()

df_clean = df_clean.drop_duplicates()

df_clean = df_clean.dropna(subset=['subscriber_key'])
df_clean['node_id'] = df_clean['node_id'].fillna('unknown')
df_clean['partner_code'] = df_clean['partner_code'].fillna('no_partner')

df_clean.loc[df_clean['duration_sec'] < 0, 'duration_sec'] = 0
df_clean.loc[df_clean['bytes_down'] < 0, 'bytes_down'] = 0

df_clean['event_ts'] = pd.to_datetime(df_clean['event_ts'], format='mixed', errors='coerce')

df_clean['service_type'] = df_clean['service_type'].astype(str).str.lower().str.strip()
df_clean['direction'] = df_clean['direction'].astype(str).str.lower().str.strip()

print(f"После очистки: {len(df_clean):,} записей")
print()

# ============================================================
# Загрузка tickets (все дни, с пропуском повреждённых)
# ============================================================
ticket_files = sorted(glob.glob(os.path.join(DATA_PATH, 'raw', 'tickets', 'dt=*', 'tickets.csv')))

ticket_list = []
for f in ticket_files:
    try:
        ticket_list.append(pd.read_csv(f))
    except (UnicodeDecodeError, pd.errors.ParserError):
        pass

df_tickets = pd.concat(ticket_list, ignore_index=True)

print(f"Tickets загружено: {len(df_tickets):,} записей")
print()

# ============================================================
# Агрегация tickets по абоненту
# ============================================================
tickets_agg = df_tickets.groupby('subscriber_key').agg(
    ticket_count=('ticket_id', 'count'),
    main_category=('category', lambda x: x.mode()[0] if len(x) > 0 else 'unknown'),
    main_channel=('channel', lambda x: x.mode()[0] if len(x) > 0 else 'unknown'),
    retention_contact=('retention_contact', 'max')
).reset_index()

print(f"Агрегировано tickets: {len(tickets_agg):,} абонентов")
print()

# ============================================================
# Загрузка telemetry (все дни, с пропуском повреждённых)
# ============================================================
telemetry_files = sorted(glob.glob(os.path.join(DATA_PATH, 'raw', 'telemetry', 'dt=*', 'telemetry.jsonl')))

telemetry_list = []
for f in telemetry_files:
    try:
        telemetry_list.append(pd.read_json(f, lines=True))
    except (UnicodeDecodeError, ValueError):
        pass

df_telemetry = pd.concat(telemetry_list, ignore_index=True)

telemetry_agg = df_telemetry.groupby('node_id').agg(
    avg_load=('load_pct', 'mean'),
    max_load=('load_pct', 'max'),
    avg_error_rate=('error_rate', 'mean'),
    max_error_rate=('error_rate', 'max'),
    avg_latency=('latency_ms', 'mean'),
    avg_temperature=('temperature_c', 'mean')
).reset_index()

print(f"Telemetry агрегировано: {len(telemetry_agg):,} узлов")
print()

# ============================================================
# Агрегация CDR по абоненту
# ============================================================
cdr_agg = df_clean.groupby('subscriber_key').agg(
    total_duration=('duration_sec', 'sum'),
    avg_duration=('duration_sec', 'mean'),
    total_bytes=('bytes_down', 'sum'),
    avg_bytes=('bytes_down', 'mean'),
    total_charge=('charge', 'sum'),
    avg_charge=('charge', 'mean'),
    total_calls=('record_id', 'count'),
    first_call=('event_ts', 'min'),
    last_call=('event_ts', 'max'),
    roaming_share=('roaming_flag', 'mean'),
    unique_nodes=('node_id', 'nunique'),
    unique_regions=('region_id', 'nunique'),
    main_service=('service_type', lambda x: x.mode()[0] if len(x) > 0 else 'unknown'),
    main_tariff=('tariff_id', lambda x: x.mode()[0] if len(x) > 0 else 'unknown')
).reset_index()

print(f"Агрегировано CDR: {len(cdr_agg):,} абонентов")
print()

# ============================================================
# Соединение агрегированных данных
# ============================================================
df_merged = cdr_agg.merge(tickets_agg, on='subscriber_key', how='left')

df_merged['ticket_count'] = df_merged['ticket_count'].fillna(0)
df_merged['main_category'] = df_merged['main_category'].fillna('no_tickets')
df_merged['main_channel'] = df_merged['main_channel'].fillna('no_tickets')
df_merged['retention_contact'] = df_merged['retention_contact'].fillna(False).infer_objects(copy=False)

main_node = df_clean.groupby('subscriber_key')['node_id'].agg(
    lambda x: x.mode()[0] if len(x) > 0 else 'unknown'
).reset_index(name='main_node')

df_merged = df_merged.merge(main_node, on='subscriber_key', how='left')

df_merged = df_merged.merge(
    telemetry_agg,
    left_on='main_node',
    right_on='node_id',
    how='left'
)

print(f"CDR + Tickets + Telemetry: {len(df_merged):,} абонентов")
print()

# ============================================================
# Feature Engineering
# ============================================================
df_feat = df_merged.copy()

df_feat['first_call_hour'] = pd.to_datetime(df_feat['first_call']).dt.hour
df_feat['last_call_hour'] = pd.to_datetime(df_feat['last_call']).dt.hour
df_feat['first_call_day'] = pd.to_datetime(df_feat['first_call']).dt.dayofweek
df_feat['last_call_day'] = pd.to_datetime(df_feat['last_call']).dt.dayofweek
df_feat['is_weekend_user'] = df_feat['last_call_day'].isin([5, 6]).astype(int)

df_feat['active_days'] = (pd.to_datetime(df_feat['last_call']) - pd.to_datetime(df_feat['first_call'])).dt.days
df_feat['calls_per_day'] = df_feat['total_calls'] / (df_feat['active_days'] + 1)
df_feat['bytes_per_call'] = df_feat['total_bytes'] / (df_feat['total_calls'] + 1)
df_feat['charge_per_call'] = df_feat['total_charge'] / (df_feat['total_calls'] + 1)
df_feat['duration_per_call'] = df_feat['total_duration'] / (df_feat['total_calls'] + 1)

df_feat['days_since_last_call'] = (pd.Timestamp('2026-01-01') - pd.to_datetime(df_feat['last_call'])).dt.days

df_feat['log_total_bytes'] = np.log1p(df_feat['total_bytes'].clip(lower=0))
df_feat['log_avg_bytes'] = np.log1p(df_feat['avg_bytes'].clip(lower=0))
df_feat['log_bytes_per_call'] = np.log1p(df_feat['bytes_per_call'].clip(lower=0))

print(f"Признаков создано: {len(df_feat.columns)-1}")
print(f"Абонентов: {len(df_feat):,}")
print()

# ============================================================
# Приведение типов перед сохранением
# ============================================================
string_cols = ['subscriber_key', 'main_node', 'node_id', 'main_service', 'main_tariff', 'main_category', 'main_channel']
for col in string_cols:
    if col in df_feat.columns:
        df_feat[col] = df_feat[col].astype(str)

date_cols = ['first_call', 'last_call', 'last_call_dt']
for col in date_cols:
    if col in df_feat.columns:
        df_feat = df_feat.drop(columns=[col])

df_feat = df_feat.fillna(0)

# ============================================================
# Сохранение промежуточного результата
# ============================================================
os.makedirs('/content/drive/MyDrive/processed', exist_ok=True)
df_feat.to_parquet('/content/drive/MyDrive/processed/features.parquet', index=False, engine='pyarrow')
print("Признаки сохранены: /content/drive/MyDrive/processed/features.parquet")
print()

# ============================================================
# Формирование целевой переменной
# ============================================================
churn_path = os.path.join(DATA_PATH, 'reference', 'churn_truth.csv')
df_churn = pd.read_csv(churn_path)

print(f"Churn truth загружено: {len(df_churn):,} записей")
print()

df_churn['churned'] = df_churn['churned'].astype(int)

df_model = df_feat.merge(
    df_churn[['subscriber_key', 'churned']],
    on='subscriber_key',
    how='inner'
)

df_model['churned'] = df_model['churned'].astype(int)

print(f"Данные для модели: {len(df_model):,} абонентов")
print(f"Признаков: {len(df_model.columns)-2}")
print()

churn_rate = df_model['churned'].mean()
print(f"Доля ушедших: {churn_rate*100:.2f}%")
print(f"Доля оставшихся: {(1-churn_rate)*100:.2f}%")
print()

df_model.to_parquet('/content/drive/MyDrive/processed/model_data.parquet', index=False, engine='pyarrow')
print("Данные для модели сохранены: /content/drive/MyDrive/processed/model_data.parquet")
print()

report = f"""
# Отчёт по формированию данных для модели

## Источники
- CDR: {len(df_clean):,} записей
- Tickets: {len(df_tickets):,} записей
- Telemetry: {len(df_telemetry):,} записей

## Признаки
- Всего признаков: {len(df_model.columns)-2}
- Абонентов: {len(df_model):,}

## Целевая переменная
- Доля ушедших: {churn_rate*100:.2f}%
- Доля оставшихся: {(1-churn_rate)*100:.2f}%
"""

with open('target_report.md', 'w', encoding='utf-8') as f:
    f.write(report)

print("Отчёт сохранён: target_report.md")