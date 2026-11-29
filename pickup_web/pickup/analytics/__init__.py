"""관리자 Analytics Dashboard (서버 쪽)

db               분석용 테이블 + 기록 함수 (AnalyticsDB). customer_history.db 에 테이블만 추가
common           한국 시간, 기간·상품 필터 (Filters), '데이터 수집 중' 표시
탭 5개 + 실험: 오늘 운영 · 판매 · 고객 · 재고 · 추천 · 로봇 · 포장 · 실험 (static/js/analytics.js)
sales            매출 · 판매 (오늘 운영, 판매 · 고객 탭)
customers        신규 · 재구매 고객, 상품 간 lift (판매 · 고객, 추천 탭)
inventory        재고 (보충 필요 · 품절 · 카메라 불일치 · 회전율, 목표 재고)
recommendations  추천 성과 (rec_events)
robot            로봇 작업 (RobotTracker 가 /order_status 로 robot_logs 기록)
experiments      오프라인 실험 결과 파일 (LLM 입력 방식 비교, 추천 Hit@3)
service          기록 + 탭별 조회·캐시 (Analytics). PickupService.analytics

자세한 내용은 README.md
"""
from .db import AnalyticsDB
from .service import Analytics

__all__ = ["Analytics", "AnalyticsDB"]
