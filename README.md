# iot-ae-tinyml

Day 1: python scripts/smoke_test.py

Order of execution (project root, venv active):

    python src/01_explore.py
    python src/02_prepare.py
    python src/03_train.py
    python src/04_evaluate_fp32.py
    python src/05_quantize_compare.py

    bash scripts/make_certs.sh
    mosquitto -c config/mosquitto.conf -v        # leave running in a second terminal
    python src/10_bench_hmac.py
    python src/11_bench_mqtt.py --runs 5 --n 1000 --conn 30
    python src/12_attack_tests.py

Outputs go to results/ and models/. Nothing here measures microcontroller latency, RAM or energy.
