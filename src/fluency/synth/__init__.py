"""Speech generation back-ends. Each run_*.py runs in its own Python 3.11 venv
(envs/<name>, see setup_envs.sh) because XTTS, F5-TTS and Seed-VC pin
incompatible library versions. They share one JSONL job interface (common.py)
so the orchestrator (fluency.stage2) can drive any of them in a subprocess and
each model is loaded once per batch.
"""
