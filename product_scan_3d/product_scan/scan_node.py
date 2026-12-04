"""ROS 2 action server `product_scan` for the pick-and-place supervisor.

    python -m product_scan.scan_node --config config/scan_node.toml

Goal (rokey_interfaces/action/ProductScan): product_id, side, observation.
One goal at a time; the supervisor sends it while the robot idles at HOME_J, and
every job starts and ends there:
- side observe: observation pose -> one picture of the scan zone -> HOME_J; the
  result has the object found (observation id, centre, height, footprint, shape)
  or the zone problem.
- side up/down with an observation: plan around the measured object (down reuses
  the upright plan within 10 mm), then orbit with captures.
- side up/down without one: the product's pre-made, approved plan (fixed place).
After a successful `down` scan the run is processed in the background
(correction, merge, centre of mass, grip points); progress and results are
published as JSON on /product_scan/status.

Real motion needs mode = "real" and the approved plan id of every product in the
settings file: that file is the operator's confirmation. A plan made around a
measured object is approved by voice instead: the first goal only plans and returns
needs_approval with the plan id, the same goal with approved_plan drives it.
"""

import argparse
import json
import sys
import threading

ACTION = "product_scan"
STATUS_TOPIC = "product_scan/status"


class ScanNode:
    def __init__(self, settings, node, log=print):
        from rclpy.action import ActionServer, CancelResponse, GoalResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rokey_interfaces.action import ProductScan
        from std_msgs.msg import String

        from .orbit import ArmModel

        self.settings, self.node, self.log = settings, node, log
        self.Action, self.String = ProductScan, String
        self.lock, self.busy = threading.Lock(), False
        self.processing, self.worker = None, None  # last processing state, its thread
        self.state = dict(state="starting")
        group = ReentrantCallbackGroup()
        self.publisher = node.create_publisher(String, STATUS_TOPIC, 10)
        self.model = ArmModel(str(settings.urdf))
        self.GoalResponse, self.CancelResponse = GoalResponse, CancelResponse
        self.server = ActionServer(
            node,
            ProductScan,
            ACTION,
            self.execute,
            goal_callback=self.accept,
            cancel_callback=lambda goal: CancelResponse.ACCEPT,
            callback_group=group,
        )
        node.create_timer(1.0, self.publish, callback_group=group)
        self.set_state(state="idle", mode=settings.mode)

    def set_state(self, **values):
        self.state = values
        self.publish()

    def publish(self):
        data = dict(self.state, mode=self.settings.mode, processing=self.processing)
        self.publisher.publish(
            self.String(data=json.dumps(data, ensure_ascii=False, default=str))
        )

    def accept(self, request):
        with self.lock:
            if self.busy:
                return self.GoalResponse.REJECT
            self.busy = True
        return self.GoalResponse.ACCEPT

    def execute(self, handle):
        from .scan_job import JobRefused, ScanJob

        goal = handle.request
        observation = getattr(goal, "observation", "")
        approved = getattr(goal, "approved_plan", "")
        result = empty_result()
        robot = None
        try:
            from .orbit_drive import DoosanRobot

            self.set_state(state="busy", product_id=goal.product_id, side=goal.side)
            robot = DoosanRobot(self.settings.namespace)
            open_camera = None
            if self.settings.mode == "real":
                from .orbit_capture import RosCamera

                open_camera = RosCamera
            job = ScanJob(self.settings, robot, self.model, open_camera, self.log)

            def feedback(state, done, total):
                message = self.Action.Feedback(state=state, done=done, total=total)
                handle.publish_feedback(message)
                self.set_state(
                    state="busy",
                    product_id=goal.product_id,
                    side=goal.side,
                    step=state,
                    done=done,
                    total=total,
                )

            cancelled = lambda: handle.is_cancel_requested
            if goal.side == "observe":
                result.update(job.observe(feedback, cancelled))
            else:
                result.update(
                    job.run(goal.product_id, goal.side, feedback, cancelled, observation, approved)
                )
            if result["success"] and goal.side == "down" and self.settings.process:
                result["processing"] = self.start_processing(
                    goal.product_id, result["session"]
                )
        except JobRefused as exc:
            result["message"] = f"Refused, nothing moved: {exc}"
        except Exception as exc:  # unexpected: report, never move again by itself
            result["at_home"] = False
            result["message"] = f"{type(exc).__name__}: {exc}"
        finally:
            if robot is not None:
                robot.close()
            with self.lock:
                self.busy = False
        self.log(f"product_scan {goal.product_id} {goal.side} {observation}: {result['message']}")
        self.set_state(
            state="idle" if result["at_home"] else "stopped",
            last=dict(product_id=goal.product_id, side=goal.side, **result),
        )
        if handle.is_cancel_requested:
            handle.canceled()
        elif result["success"]:
            handle.succeed()
        else:
            handle.abort()
        fields = self.Action.Result.get_fields_and_field_types()
        return self.Action.Result(**{k: v for k, v in result.items() if k in fields})

    def start_processing(self, product_id, session):
        """Session .../run-*/down -> process that run in the background."""
        from pathlib import Path

        from .scan_process import process_run

        if not session or (self.worker is not None and self.worker.is_alive()):
            return False
        run = Path(session).parent
        self.processing = dict(product_id=product_id, run=str(run), status="running")

        def work():
            try:
                summary = process_run(
                    run, product_id, self.settings, log=lambda text: None
                )
                self.processing = dict(
                    product_id=product_id,
                    run=str(run),
                    status=summary["status"],
                    problems=summary["problems"],
                    summary=str(run / "processed" / "summary.json"),
                )
            except Exception as exc:
                self.processing = dict(
                    product_id=product_id, run=str(run), status="failed", error=str(exc)
                )
            self.publish()

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        return True


def empty_result():
    """Every field of the ProductScan result, before the job fills them in."""
    return dict(
        success=False,
        at_home=True,
        session="",
        captured=0,
        planned=0,
        missed=[],
        processing=False,
        message="",
        plan_id="",
        plan_reused=False,
        needs_approval=False,
        observation="",
        zone_problem="",
        speech="",
        centre_x_m=0.0,
        centre_y_m=0.0,
        height_m=0.0,
        diameter_m=0.0,
        width_m=0.0,
        depth_m=0.0,
        yaw_deg=0.0,
        shape="",
    )


def main(argv=None):
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.utilities import remove_ros_args

    from .scan_job import load_job_settings

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="Scan node settings (.toml)")
    args = parser.parse_args(remove_ros_args(sys.argv if argv is None else argv)[1:])
    settings = load_job_settings(args.config)
    rclpy.init()
    node = rclpy.create_node("product_scan")
    try:
        ScanNode(settings, node)
        print(
            f"product_scan: ready ({settings.mode}), fixed plans {sorted(settings.plans)}, "
            f"observe {'on' if settings.observe else 'off'}",
            flush=True,
        )
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
