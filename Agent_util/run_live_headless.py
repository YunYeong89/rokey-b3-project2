"""Headless run of the live launch path (no viewer, no OpenCV windows) for checking --detect options end to end.

Physics + camera shared memory + ArmShm run in a child process exactly as sim/simulation.py wires them; this process
builds the detect_obj stream from the given detect arguments and drives InstructionStream's inference loop without
the display. Instructions are fed like the teleop `i` key (stream.set_instruction on the inference thread).

    ~/miniconda3/envs/ur_vision/bin/python Agent_util/run_live_headless.py --seconds 400 -- \
        --grasp --model sam3 --instruction "coke"

Overlays are saved every --snapshot s to Agent_util/live_headless/<tag>/; the physics child dumps the free-body
positions at exit to bodies.json.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def physics(stop, out, pose):
    import mujoco
    from sim import robot
    from sim.simulation import Simulation
    from sim.camera import CameraWindows
    from sim.teleop import Teleop
    simulation = Simulation(pose=pose)
    model, data = simulation.model, simulation.data
    camera = CameraWindows(robot.SCENE, windows=False)
    teleop = Teleop(model, data)
    anchor = time.perf_counter() - data.time
    try:
        while not stop.is_set():
            now = time.perf_counter() - anchor
            if abs(now - data.time) > 0.1:
                anchor, now = time.perf_counter() - data.time, data.time
            teleop.apply(data)
            while data.time < now:
                mujoco.mj_step(model, data)
                camera.update(data)
            time.sleep(1 / 120)
    finally:
        bodies = {}
        for b in range(model.nbody):
            body = model.body(b)
            if body.jntnum[0] and model.jnt_type[body.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE:
                bodies[body.name] = dict(pos=data.xpos[b].round(4).tolist(), quat=data.xquat[b].round(3).tolist())
        Path(out).write_text(json.dumps(dict(time=data.time, bodies=bodies), indent=1))
        camera.close()
        teleop.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=300)
    parser.add_argument('--snapshot', type=float, default=5.0)
    parser.add_argument('--tag', default='run')
    parser.add_argument('--pose', default='homepose')
    parser.add_argument('--until-done', action='store_true', help='Stop when the search reaches state done.')
    parser.add_argument('--feed', nargs='*', default=[],
                        help='Instructions submitted one by one (like teleop i) each time the search is done/waiting.')
    parser.add_argument('detect', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    detect = [a for a in args.detect if a != '--']
    out = ROOT / 'Agent_util/live_headless' / args.tag
    out.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context('spawn')
    stop = context.Event()
    child = context.Process(target=physics, args=(stop, str(out / 'bodies.json'), args.pose))
    child.start()
    import cv2
    import numpy as np
    from vision.bridge import create_sim_parser, create_stream
    stream_args = create_sim_parser().parse_args(detect)
    stream = create_stream(stream_args)
    stream.source = stream.open_source()
    if stream.instruction:
        stream.set_instruction(stream.instruction)
    start, last_shot, previous, last_note = time.time(), 0.0, 0, None
    feed = list(args.feed)
    try:
        while time.time() - start < args.seconds and child.is_alive():
            frame_id, stamp, frame = stream.source.read(timeout=1.0)
            if frame_id == previous:
                time.sleep(0.005)
                continue
            previous = frame_id
            overlay, status = stream.process(frame)
            if status != last_note:
                print(f'[{time.time() - start:6.1f}s sim {stream.source.stamp:6.1f}] {status}', flush=True)
                last_note = status
            if time.time() - last_shot > args.snapshot:
                cv2.imwrite(str(out / f'{int(time.time() - start):04d}.jpg'), overlay)
                last_shot = time.time()
            search = getattr(stream, 'search', None)
            if feed and search is not None and search.state in ('done', 'waiting'):
                cv2.imwrite(str(out / f'done_{len(args.feed) - len(feed)}.jpg'), overlay)
                text = feed.pop(0)
                print(f'--- feeding instruction: {text}', flush=True)
                stream.instruction = text
                stream.set_instruction(text)
                continue
            if args.until_done and search is not None and search.state == 'done':
                cv2.imwrite(str(out / 'done.jpg'), overlay)
                time.sleep(2.0)
                break
    finally:
        stop.set()
        child.join(timeout=10)
        stream.source.close()
    print(json.loads((out / 'bodies.json').read_text()) if (out / 'bodies.json').exists() else 'no bodies.json')


if __name__ == '__main__':
    main()
