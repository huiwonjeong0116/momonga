# Marigold V2

[공식 저장소](https://github.com/huawei-bayerlab/marigold-v2)의 [실험 당시 커밋](https://github.com/huawei-bayerlab/marigold-v2/commit/9926d93b0780de5f64bee20895b25a56a98ffbf8)을 수정 없이 Git 번들로 보관한다.

프로젝트 루트에서 `python main.py setup`을 실행하면 Git이 인터넷 연결 없이 `marigold-v2.bundle`에서 `third_party/marigold-v2/`를 복원한다. 최초 복원 전에 [SHA-256](marigold-v2.bundle.sha256)을 확인한다. 이미 복원돼 있으면 커밋과 추적 파일의 변경 여부를 확인하며 기존 작업을 덮어쓰지 않는다.

고정 커밋은 `9926d93b0780de5f64bee20895b25a56a98ffbf8`이다. [LICENSE](LICENSE)와 [NOTICE](NOTICE)는 공식 저장소 원문이다. 모델 가중치, 평가 데이터, Python 패키지는 번들에 포함하지 않았다.

공식 평가 환경은 [실행 안내](../docs/reproduction.md)를 따른다. 저장된 점수를 집계하는 `evaluate` 명령은 공식 코드 복원 없이 실행할 수 있다.
