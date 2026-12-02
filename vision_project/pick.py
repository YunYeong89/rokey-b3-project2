"""Wait at scan pose and pick/place web orders, using SAM3.1 and frontal normal picks by default."""


def main():
    import rclpy
    from vision_project.detection import parse_args
    from vision_project.order_pick import OrderPickDetector

    args = parse_args(normal_default=True, order_service=True, model_default='sam3')
    args.scan = args.grasp = args.pick = True
    try:
        from rokey_interfaces.srv import PickKeywords
    except ImportError as error:
        raise SystemExit('Build/source rokey_interfaces from rokey-b3-project2/ros_pkgs before running pick.') from error
    rclpy.init()
    try:
        OrderPickDetector(args, PickKeywords).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
