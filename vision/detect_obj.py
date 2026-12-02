"""SAM2.1-small and DINO-only coarse/fine clustering with instruction-time CLIP matching.

Start the simulation first, then from the project root in the ur_vision env:
    python -m vision.detect_obj                              # DINO coarse clusters; record JSON at scan_pose
    python -m vision.detect_obj --output                     # one DINO-only coarse-cluster frame, no instruction
    python -m vision.detect_obj --classify                   # instruction -> stored parent -> approach -> fine groups
    python -m vision.detect_obj --instruction soda --output   # select one stored coarse cluster
    python -m vision.detect_obj --grasp --top-k 3            # auto scan_pose/map; instruction -> category view -> stage 2
    python -m vision.detect_obj --grasp --pick               # ... then pick the best pose
    python -m vision.detect_obj --grasp --model sam3          # SAM3-native text grounding in both stages
    python -m vision.detect_obj --inventory                   # visit every category, count configs/inventory.json items
Or let launch.sh start it as the only camera window: ./launch/launch.sh --detect [--grasp] (teleop key i sets the
instruction)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also allow `python vision/detect_obj.py`
from vision.bridge import create_stream, create_sim_parser  # noqa: E402

import cv2  # noqa: E402


def main():
    parser = create_sim_parser()
    args = parser.parse_args()
    if args.output and (args.grasp or args.classify or args.inventory):
        parser.error("--grasp / --classify / --inventory move the arm over many frames; use the stream without --output.")
    if args.inventory and (args.grasp or args.classify):
        parser.error("--inventory runs on its own; drop --grasp / --classify.")
    stream = create_stream(args)
    if args.output is None:
        stream.run()
        return
    source = stream.open_source()
    stream.source = source  # Keep captured intrinsics/joints available to the pointcloud filter.
    frame = source.capture()
    print(f"Camera fx fy cx cy {source.intrinsics.round(2).tolist()}, base<-camera position "
          f"{source.pose[:3, 3].round(3).tolist()} m")
    source.close()
    stream.set_instruction(args.instruction)
    overlay, status = stream.process(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), overlay)
    print(f"Saved {args.output} | {args.instruction} | {status}")


if __name__ == "__main__":
    main()
