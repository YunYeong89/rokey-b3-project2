"""웹 테스트 공통 — 주문 때 담는 순서 계획은 무게 순서로 (실제 OpenAI 를 부르지 않게. LLM 은 test_plan.py 에서 가짜로)"""
import os

os.environ.setdefault("PICKUP_PLAN_PRIORITY", "weight")
os.environ.setdefault("PICKUP_PLAN_ASYNC", "0")       # 주문 응답 전에 /order 까지 (기존 테스트가 바로 확인함). 뒤에서 하는 경로는 test_plan.py
