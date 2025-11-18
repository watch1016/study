import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# 1. 데이터 로드
df = pd.read_csv("StudentsPerformance_clean.csv")

# 2. 평균 점수 컬럼 생성
df["avg_score"] = df[["math score", "reading score", "writing score"]].mean(axis=1)

# 3. 입력 피처(X), 타깃(y) 정의
cat_cols = ['gender',
            'race/ethnicity',
            'parental level of education',
            'lunch',
            'test preparation course']

X = df[cat_cols]
y = df["avg_score"]

# 4. 학습/테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 5. 전처리기: 범주형 변수 원-핫 인코딩
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

# 6-1. 베이스라인 모델: 랜덤포레스트
rf_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_pipe = Pipeline([
    ("preprocess", preprocess),
    ("model", rf_model)
])

# 6-2. 메인 후보 모델: XGBoost
xgb_model = XGBRegressor(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_pipe = Pipeline([
    ("preprocess", preprocess),
    ("model", xgb_model)
])

# 7. 교차 검증으로 성능 비교 (R^2 기준)
for name, model in [("RandomForest", rf_pipe),
                    ("XGBoost", xgb_pipe)]:
    scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    print(f"{name} CV 평균 R^2: {scores.mean():.4f} (+/- {scores.std():.4f})")

# 8. 최종 모델 학습 및 테스트셋 평가 (예: XGBoost 사용)
xgb_pipe.fit(X_train, y_train)
y_pred = xgb_pipe.predict(X_test)

rmse = mean_squared_error(y_test, y_pred, squared=False)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== XGBoost Test 성능 ===")
print(f"RMSE: {rmse:.3f}")
print(f"MAE : {mae:.3f}")
print(f"R^2 : {r2:.4f}")
