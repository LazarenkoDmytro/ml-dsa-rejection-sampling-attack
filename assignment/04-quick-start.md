# Швидкий старт: Lattice Estimator та NIST ACVP

## 1. Швидкий старт Lattice Estimator (SageMath / CoCalc / Docker)

- для ML-KEM розмірність $n = m = 256 \cdot k$, $q = 3329$;
- для ML-DSA маємо $n = 256 \cdot \ell$, $m = 256 \cdot k$, $q = 8380417$ і розподіл `ND.Uniform(-eta, eta)`;
- для порівняння з Core-SVP зі специфікацій [6], [7] використовуйте модель вартості `RC.ADPS16` (стандартна `RC.BDGL16` рахує кількість вентилів і дає оцінки на 20–30 біт вищі):

```python
from estimator import LWE, ND, RC

params = LWE.Parameters(
    n=512, q=3329, Xs=ND.CenteredBinomial(3), Xe=ND.CenteredBinomial(3), m=512
)
for attack in (LWE.primal_usvp, LWE.primal_bdd, LWE.dual):
    print(attack.__name__, attack(params, red_cost_model=RC.BDGL16))
# Швидка перевірка: LWE.estimate.rough(params)
# або: LWE.estimate(params, deny_list=("bkw", "arora_gb", "dual_hybrid"))
```

## 2. Шляхи до офіційних векторів у репозиторії `usnistgov/ACVP-Server` [10]

- **ML-KEM:** `gen-val/json-files/ML-KEM-keyGen-FIPS203/` та `ML-KEM-encapDecap-FIPS203/` (об’єднаний файл `internalProjection.json` або пара `prompt.json` / `expectedResults.json`).
- **ML-DSA:** `gen-val/json-files/ML-DSA-sigGen-FIPS204/` та `ML-DSA-sigVer-FIPS204/`. Для liboqs/OpenSSL обирайте групи `VAL` (ML-KEM) або `signatureInterface: "external"` + `preHash: "pure"` (ML-DSA).
