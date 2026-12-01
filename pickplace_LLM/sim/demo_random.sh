#!/bin/bash
# 콜라 3개 + 무작위 상품 반복 시연 (run_photo.sh 와 같은 ROS 도메인 199). 옵션: --n 10 --seed 1201
source /opt/ros/jazzy/setup.bash
source "$HOME/cobot2_ws/install/setup.bash"
export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec python3 -u "$(dirname "${BASH_SOURCE[0]}")/demo_random.py" "$@"
