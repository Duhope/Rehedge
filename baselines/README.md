# Strict-Protocol External Baseline Adapters

All first-party adapter scripts and protocol wrappers in this directory are released under the repository's **MIT License**. To keep licensing unambiguous and avoid redistributing third-party **GPL-3.0** repositories inside an MIT package, upstream baseline sources are referenced at their exact pinned commits/checksums below and placed under `baselines/external/` (ignored by Git) when running external comparisons.

## Upstream Repositories, Versions & Pinned Revisions

1. **DBAL** (*Information Sciences*, 2024; GNU GPL v3.0; MOA `2021.07.0` / OpenJDK `17.0.14`)
   - Repository: <https://github.com/gabrieljaguiar/DBAL>
   - Pinned commit: `1066823965186a93fa438daa2ff6c19b07757aa3` (`1066823`)
   - Place under: `baselines/external/official/DBAL/gabrieljaguiar-DBAL-1066823/`

2. **BOS** (*ACM SAC*, 2023; GNU GPL v3.0; MOA `2021.07.0` / OpenJDK `17.0.14`)
   - Repository: <https://github.com/canoalberto/budgetbasedoversampling>
   - Pinned commit: `8e9a3d08efbcdd6982b23f97ea04f4b39e8166a9` (`8e9a3d0`)
   - Place under: `baselines/external/official/BOS/canoalberto-budgetbasedoversampling-8e9a3d0/`
   - Run `python baselines/setup_official_baselines.py` to download and verify the dependency-bundled MOA runtime JAR (`SHA-256: 938f8f52b2031f649b40bbb13b38a339f96559a72606b9d366b5c4a40760fbb4`).

3. **Awesome-OL** (OALE, CogDQS, MTSGABL, DSAAI; GNU GPL v3.0; `scikit-multiflow==0.5.3`)
   - Repository: <https://github.com/liuzy0708/Awesome-OL>
   - Place under: `baselines/external/Awesome-OL-main/`
   - Pinned upstream file SHA-256 checksums:
     - `classifier/clf_BLS.py`: `c74a12008807bfe0dfae27f8c6cde4fd79d734280285daffc22bbc488150e1ba`
     - `OAL_classifier/clf_OALE.py`: `4bc3068eed86945bed7ee631b63cde86115e253a36c06ded63d8ed515c6f6b19`
     - `OAL_strategies/str_CogDQS.py`: `1203f69d7e469799312e1e3f549fbd8c900a1111fa426a1ad3c1a4bd9e2759fe`
     - `OAL_strategies/str_MTSGQS.py`: `cff5cabc2bf4ac116e6a48939b0638a3d5b44757dda4743fb6aa7859ac424367`
     - `OAL_strategies/str_DSA_AI.py`: `3466f9c34a2943978084c0b116a7b4b5e16eff8a5a86baa0a9f88ae8cef4fe94`

## Running the Strict-Protocol Baseline Adapters

```bash
# 1. BOS and DBAL (requires OpenJDK 17 on PATH or JAVA_HOME)
python baselines/prepare_moa_baselines.py --datasets all
python baselines/setup_official_baselines.py
python baselines/build_official_baseline_jars.py
python baselines/run_official_stream_baselines.py --methods bos,dbal --datasets all --budgets 0.03,0.05,0.10,0.20 --seeds 0-4

# 2. OALE, CogDQS, MTSGABL, and DSAAI (requires scikit-multiflow==0.5.3)
python baselines/run_awesome_ol_strict_baselines.py --methods oale,cogdqs,mtsgabl,dsaai --datasets all --budgets 0.03,0.05,0.10,0.20 --seeds 0-4
```
