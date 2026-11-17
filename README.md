# Thermal Weld Anomaly Detection — 열화상 용접 이상 감지

<!-- generated-demo-preview -->
![실행 결과 미리보기](docs/preview.svg)

**실행 결과:** [예제 보고서](examples/demo/report.html) · **실행/EXE 빌드:** [BUILDING.md](BUILDING.md)

보고서는 저장소를 내려받은 뒤 브라우저로 열면 됩니다. 그림은 포함된 합성 데이터 또는 설계 예제의 실제 계산 결과입니다.
<!-- end-generated-demo-preview -->

정상 온도행렬의 공간 패턴을 PCA로 학습하고 **재구성 잔차 RMSE**로 이상을 점수화하는 독립 실행 프로젝트입니다. 최대 온도 임계값 방식과 비교하고 잔차 지도를 HTML로 표시합니다.

## 실행

Python 3.10 이상이 필요합니다.

```bash
python -m pip install -r requirements.txt
python app.py --demo --output output
python -m unittest discover -s tests -v
```

`output/report.html`을 브라우저에서 열면 외부 인터넷 없이 그래프와 온도 지도를 볼 수 있습니다. `run_windows.bat`은 설치 후 같은 데모를 실행합니다.

## 실제 구현한 범위

- 정상 학습 60장, 정상 임계값 보정 30장, 독립 평가 80장(정상 40/이상 40)의 **합성 24×24 온도행렬** 생성.
- 학습 평균 제거 후 SVD로 5개 주성분을 구하고 선형 복원.
- 보정용 정상 데이터 점수의 98백분위로 임계값 결정; 평가 데이터로 임계값을 조정하지 않음.
- 최대 온도 기준선도 동일한 보정 세트에서 임계값 결정.
- Precision, Recall, F1, AUROC(동점은 0.5)와 TP/FP/TN/FN 계산.
- 입력·재구성·잔차를 동일 사례에 나란히 표시. 사례 간 색 범위 일치.
- 모델 `pca_model.npz`, `metrics.json`, 프레임별 `predictions.csv` 내보내기.
- 파일 중복과 run_id의 분할 간 중복을 거부해 실험 단위 누수 방지.

복원식: `x_hat = ((x - mean) @ basis.T) @ basis + mean`.
이상 점수: `sqrt(mean((x - x_hat)**2))` (온도행렬이 °C일 때 °C).
예측 기준: `score > threshold`; 동점은 정상.

## 외부 온도 데이터

각 프레임은 헤더가 없는 동일 크기의 숫자 CSV입니다. 모든 값은 유한한 온도값이어야 합니다. 파일을 다음 manifest와 함께 준비합니다.

```csv
file,split,label,run_id
run01_001.csv,train,0,run01
run02_001.csv,calibration,0,run02
run03_001.csv,test,1,run03
```

위 행은 형식 예시입니다. 기본 5성분을 학습하려면 최소 6개 이상의 정상 학습 프레임이 필요합니다. `--components`를 조절할 수 있습니다. train/calibration에는 정상(0)만 허용하고 test에는 정상(0)/이상(1)을 허용합니다. run_id는 동일 용접 실험/연속 촬영 그룹을 나타내며 분할을 넘어서 재사용할 수 없습니다.

```bash
python app.py --input data/manifest.csv --components 5 --quantile 0.98 --output output
```

## 해석과 한계

이 프로젝트는 정상 데이터만 학습하는 **선형 비지도 학습**입니다. CNN, GANomaly 또는 화재 예측기가 아닙니다. 합성 데이터는 상대적으로 낮은 최고 온도를 유지하면서 주변에 국부 고온부를 추가해 두 방법의 차이를 설명하도록 설계했습니다. 따라서 합성 데이터의 높은 평가값으로 실제 용접 결함 검출 성능이나 방법의 일반적 우월성을 주장할 수 없습니다.

열화상 JPEG의 색만으로 °C를 복원하지 않습니다. 실제 적용에는 방사율·반사 온도·촬영 시점·카메라 보정과 실제 결함 정답이 필요합니다. 잔차 지도는 픽셀 오차의 시각화이며 위치 정답으로 검증한 분할 모델이 아닙니다. 실물 배터리/용접 공정을 제어하지 않습니다.

## 재현과 출처

데모 데이터와 시각화는 이 저장소 코드가 고정 난수 시드로 생성합니다. 외부 이미지·회사 자료를 포함하지 않습니다. 코드 작성에는 AI 지원을 사용했으며, 실제 장비 실측 여부와 자동 검증 결과는 별도로 기록합니다. NumPy API 참조: https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html

## 자동 검증과 Windows 실행 파일

`main`에 push하면 [Linux 시험·데모](https://github.com/muralkong/thermal-weld-anomaly-detection/actions/workflows/test.yml)와 [Windows EXE 빌드](https://github.com/muralkong/thermal-weld-anomaly-detection/actions/workflows/windows-exe.yml)가 실행됩니다. Windows 워크플로는 단위시험 → EXE 빌드 → EXE 명령줄 데모 실행을 거칩니다. 실제 성공 여부는 해당 Actions 실행 결과에서 확인합니다.

성공한 Windows 실행의 **Artifacts**에서 `thermal-weld-anomaly-detection-windows` ZIP을 내려받아 전체를 압축 해제하고 `dist/run_demo_windows.bat`을 실행합니다. 결과물 보관 기간은 14일이며, 소스 실행과 직접 재빌드 방법은 [BUILDING.md](BUILDING.md)에 있습니다.
