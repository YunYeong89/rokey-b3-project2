"""웹 테스트 공통 — 격리 설정은 isolate_env.py (pickup_web/conftest.py 가 먼저 부름)
주문 때 담는 순서 계획은 무게 순서 · 응답 전에 (실제 OpenAI 를 부르지 않게. LLM 은 test_plan.py 에서 가짜로)
"""
import isolate_env  # noqa: F401
