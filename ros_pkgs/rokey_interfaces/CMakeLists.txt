cmake_minimum_required(VERSION 3.8)
project(rokey_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/PickKeywords.srv"
  "srv/PreparePlace.srv"
  "srv/PlaceItem.srv"
  "srv/RobotCommand.srv"
  "action/PickPlace.action"
  "action/InventoryCheck.action"
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
