"""촬영 한 장 또는 전체를 Open3D로 표시한다. 촬영 파일은 변경하지 않는다."""

import argparse
import json
from pathlib import Path
import sys
import tomllib

from .table import align_table, find_table_plane


class BadCapture(ValueError):
    """이 촬영에만 해당하는 문제. 다른 촬영의 처리는 계속할 수 있다."""


def process_view(path, scan, args, correction=None):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["points_camera_m"], dtype=float)
        transform = np.asarray(data["base_from_camera"], dtype=float)
        snapshot = None
        if getattr(args, "remove_robot", False):
            from .robot_filter import read_snapshot
            snapshot = read_snapshot(data, scan["base_frame"], int(data["stamp_ns"]))
        if correction is not None:
            transform = correction.apply(
                transform, Path(path).name, str(data["camera_frame"])
            )
    if points.ndim != 2 or points.shape[1] != 3 or transform.shape != (4, 4):
        raise ValueError("점군 또는 변환행렬의 형식이 올바르지 않습니다.")
    if not np.isfinite(transform).all():
        raise ValueError("변환행렬에 유효하지 않은 값이 있습니다.")
    points = points @ transform[:3, :3].T + transform[:3, 3]
    points = points[np.isfinite(points).all(axis=1)]
    original_count = len(points)
    keep = np.ones(len(points), dtype=bool)
    if snapshot is not None:
        from .robot_filter import keep_mask
        padding_mm = args.robot_padding_mm
        keep = keep_mask(points, snapshot,
                         padding_mm / 1000 if padding_mm is not None else None)
        print(f"  로봇 제거 {int((~keep).sum()):,}점")

    if args.remove_table:
        # Z로 자르기 전 원본에서 테이블을 찾아 낮게 어긋난 촬영도 처리한다.
        try:
            normal, offset, quality = find_table_plane(
                points[keep], scan, args.table_distance_mm / 1000, args.table_band_mm / 1000
            )
        except ValueError as exc:
            raise BadCapture(str(exc)) from exc
        keep &= points @ normal + offset > args.table_distance_mm / 1000
        if args.align_table:
            points = align_table(points, normal, offset, scan)
        print(
            f"  테이블 Z={quality['height_m'] * 1000:.2f} mm / "
            f"기울기={quality['tilt_deg']:.2f}° / RMS={quality['rms_mm']:.2f} mm"
        )

    if not args.raw:
        lo, hi = np.asarray(scan["roi_min_m"]), np.asarray(scan["roi_max_m"])
        inside = ((points >= lo) & (points <= hi)).all(axis=1)
        points, keep = points[inside], keep[inside]
    removed, points = points[~keep], points[keep]
    if not len(points):
        raise BadCapture("표시할 점이 없습니다. ROI를 확인하거나 --raw를 사용하세요.")
    print(
        f"  원본 {original_count:,}점 / 제거 {len(removed):,}점 / 표시 {len(points):,}점"
    )
    return points, removed, original_count


def main(argv=None, root=None):
    root = Path.cwd() if root is None else Path(root)
    parser = argparse.ArgumentParser(
        description="촬영 한 장 또는 --all로 전체 합쳐 보기. 기본으로 촬영 당시 ROI를 적용합니다."
    )
    parser.add_argument(
        "index", nargs="?", type=int, help="촬영 번호: 0=첫 번째(기본), 1=두 번째"
    )
    parser.add_argument(
        "--all", action="store_true", help="모든 촬영을 각각 처리한 뒤 합쳐 표시"
    )
    parser.add_argument(
        "--session",
        default="data/test01_scan",
        help="세션 폴더 (상대경로는 현재 폴더, ./view_scan.py는 그 파일 기준)",
    )
    parser.add_argument("--raw", action="store_true", help="ROI 없이 원본 전체 표시")
    parser.add_argument("--config", help="촬영 당시 ROI 대신 이 TOML 파일의 ROI 적용")
    parser.add_argument("--remove-robot", action="store_true",
                        help="저장된 로봇 형상과 촬영 시점 TF로 로봇 제거 (새 촬영만)")
    parser.add_argument("--robot-padding-mm", type=float,
                        help="로봇 제거 여유 덮어쓰기, 0~50 mm (기본: 촬영 시 저장값)")
    parser.add_argument(
        "--camera-correction",
        help="scan_calibration.py가 만든 보정 JSON. 검증된 촬영에만 적용됨",
    )
    parser.add_argument("--list", action="store_true", help="촬영 번호와 파일명만 출력")
    parser.add_argument(
        "--info",
        action="store_true",
        help="점 개수와 좌표 범위만 출력하고 GUI는 열지 않음",
    )
    parser.add_argument(
        "--remove-table",
        action="store_true",
        help="촬영별 테이블 평면과 그 아래 점을 자동 제거",
    )
    parser.add_argument(
        "--align-table",
        action="store_true",
        help="--remove-table과 함께: 촬영별 바닥 높이·기울기를 support_z_m에 맞춤 (X/Y·yaw 정밀 정합은 별도)",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="--all --remove-table --align-table과 함께: 물체 측면 기준 XY/yaw 정합",
    )
    parser.add_argument(
        "--reference",
        type=int,
        default=0,
        help="정합 기준 촬영 번호 (기본 0, 해당 촬영은 고정)",
    )
    parser.add_argument(
        "--registration-max-shift-mm",
        type=float,
        default=20.0,
        help="촬영별 XY 보정 이동량 상한 (mm, 기본 20)",
    )
    parser.add_argument(
        "--registration-max-yaw-deg",
        type=float,
        default=10.0,
        help="수직축 회전 보정 상한 (deg, 기본 10)",
    )
    parser.add_argument(
        "--exclude-unstable",
        action="store_true",
        help="정합에서 불안정으로 표시한 촬영을 합친 결과에서 제외",
    )
    parser.add_argument(
        "--registration-report", help="촬영별 정합 지표와 보정량을 새 JSON 파일로 저장"
    )
    parser.add_argument(
        "--table-distance-mm",
        type=float,
        default=3.0,
        help="테이블 평면 위 제거 여유 (mm, 기본 3)",
    )
    parser.add_argument(
        "--table-band-mm",
        type=float,
        default=50.0,
        help="support_z_m 위아래 평면 탐색 범위 (mm, 기본 50)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="--remove-table 또는 --remove-robot과 함께: 제거된 점도 회색으로 표시",
    )
    parser.add_argument(
        "--output", help="표시할 점군을 새 PLY 파일로 저장 (기존 파일 덮어쓰기 금지)"
    )
    args = parser.parse_args(argv)
    if args.compare and not (args.remove_table or args.remove_robot):
        parser.error("--compare는 --remove-table 또는 --remove-robot과 함께 사용하세요.")
    if args.robot_padding_mm is not None:
        if not args.remove_robot or not 0 <= args.robot_padding_mm <= 50:
            parser.error("--robot-padding-mm은 --remove-robot과 함께 0~50 mm로 지정하세요.")
    if args.align_table and not args.remove_table:
        parser.error("--align-table은 --remove-table과 함께 사용하세요.")
    if args.all and args.index is not None:
        parser.error("촬영 번호와 --all 중 하나만 지정하세요.")
    if args.register and not (args.all and args.remove_table and args.align_table):
        parser.error(
            "--register는 --all --remove-table --align-table과 함께 사용하세요."
        )
    if (args.exclude_unstable or args.registration_report) and not args.register:
        parser.error(
            "--exclude-unstable과 --registration-report는 --register와 함께 사용하세요."
        )
    if not (
        0 < args.registration_max_shift_mm < float("inf")
        and 0 <= args.registration_max_yaw_deg < float("inf")
    ):
        parser.error(
            "정합 이동량 상한은 양수, 회전 상한은 0 이상의 유한한 값이어야 합니다."
        )
    if not (0 < args.table_distance_mm < args.table_band_mm < float("inf")):
        parser.error("0 < --table-distance-mm < --table-band-mm 이어야 합니다.")

    def resolve(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else root / path

    folder = resolve(args.session)
    files = sorted(folder.glob("view-*.npz"))
    if not files:
        parser.error(f"촬영 파일이 없습니다: {folder}")
    if args.list:
        for index, path in enumerate(files):
            print(f"[{index}] {path.name}")
        return 0
    index = 0 if args.index is None else args.index
    if not args.all and not 0 <= index < len(files):
        parser.error(f"촬영 번호는 0~{len(files) - 1} 범위로 지정하세요.")

    try:
        import numpy as np

        correction = None
        if args.camera_correction:
            from .correction import load_correction

            correction = load_correction(resolve(args.camera_correction))
            print(f"카메라 TF 임시 보정 적용: {args.camera_correction}")
        scan = None
        if not args.raw or args.remove_table or args.remove_robot:
            if args.config:
                with resolve(args.config).open("rb") as stream:
                    scan = tomllib.load(stream)["scan"]
                source = str(resolve(args.config))
            else:
                scan = json.loads((folder / "session.json").read_text())["scan"]
                source = "session.json (촬영 당시 설정)"
            lo, hi = np.asarray(scan["roi_min_m"]), np.asarray(scan["roi_max_m"])
            if (
                lo.shape != (3,)
                or hi.shape != (3,)
                or not np.isfinite([lo, hi]).all()
                or np.any(hi <= lo)
            ):
                raise ValueError("ROI 최소/최대 좌표를 확인하세요.")
        if not args.raw:
            print(f"ROI: {source}")
        selected = list(enumerate(files)) if args.all else [(index, files[index])]
        frames, removed_frames = [], []
        original_count = 0
        for view_index, path in selected:
            print(f"촬영 [{view_index}]: {path.name}")
            try:
                frame, removed_frame, count = process_view(path, scan, args, correction)
            except BadCapture as exc:
                if not args.register:
                    raise ValueError(f"촬영 [{view_index}] 처리 실패: {exc}") from exc
                # 빈 점군으로 두면 정합에서 건너뛴 촬영으로 보고된다.
                print(f"  경고: {exc}", file=sys.stderr)
                frame = removed_frame = np.empty((0, 3))
                count = 0
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"촬영 [{view_index}] 처리 실패: {exc}") from exc
            frames.append(frame)
            removed_frames.append(removed_frame)
            original_count += count
        registration = None
        shown_count = len(selected)
        if args.register:
            from .planar import apply_planar, register_frames

            frames, reports = register_frames(
                frames,
                support_z=float(scan["support_z_m"]),
                max_shift=args.registration_max_shift_mm / 1000,
                max_yaw_deg=args.registration_max_yaw_deg,
                reference=args.reference,
            )
            labels = {
                "anchor": "기준",
                "accepted": "보정 적용",
                "unchanged": "기존 위치 유지",
                "unstable": "불안정·보정 미적용",
            }
            print("정합 평가: 2 mm 대표점과 다른 촬영의 최근접 거리 (실측 정확도 아님)")
            for report, (_, file), removed_frame in zip(
                reports, selected, removed_frames
            ):
                report["file"] = file.name
                if report["status"] == "skipped":
                    report["excluded"] = True
                    print(
                        f"  [{report['index']}] 건너뜀: 물체 표면이 부족합니다 "
                        f"({file.name}) / 합치기 제외"
                    )
                    continue
                report["excluded"] = bool(
                    args.exclude_unstable and report["status"] == "unstable"
                )
                before, after = report["before"], report["after"]
                shift = report["shift_xy_mm"]
                print(
                    f"  [{report['index']}] {labels[report['status']]} / 중앙값 "
                    f"{before['median_mm']:.2f} → {after['median_mm']:.2f} mm / "
                    f"XY [{shift[0]:.2f}, {shift[1]:.2f}] mm / yaw {report['yaw_deg']:.2f}°"
                    + (" / 합치기 제외" if report["excluded"] else "")
                    + (" / 잔여 불일치 확인 필요" if report["needs_review"] else "")
                )
                i = report["index"]
                removed_frames[i] = apply_planar(
                    removed_frame,
                    [shift[0] / 1000, shift[1] / 1000, np.deg2rad(report["yaw_deg"])],
                    report["pivot_xy_m"],
                )
            shown = [i for i, report in enumerate(reports) if not report["excluded"]]
            frames = [frames[i] for i in shown]
            removed_frames = [removed_frames[i] for i in shown]
            shown_count = len(shown)
            skipped = [r["index"] for r in reports if r["status"] == "skipped"]
            if skipped:
                print(
                    f"경고: 물체 표면이 부족한 촬영 {skipped}을(를) 건너뛰었습니다. "
                    "카메라가 너무 가까웠거나 물체가 ROI 밖인지 확인하세요.",
                    file=sys.stderr,
                )
            registration = {
                "method": "bounded_planar_point_to_plane_icp",
                "camera_correction": args.camera_correction,
                "reference_index": args.reference,
                "coordinate_frame": "table_aligned_registered",
                "constraints": {
                    "preserve_z": True,
                    "max_shift_mm": args.registration_max_shift_mm,
                    "max_yaw_deg": args.registration_max_yaw_deg,
                },
                "metrics_note": "다른 촬영의 초기 점군과 비교한 상대 겹침 지표이며 절대 치수 정확도가 아닙니다.",
                "frames": reports,
            }
        points = np.concatenate(frames)
        removed = np.concatenate(removed_frames)
        print(
            f"합계: 입력 {len(selected)}개 / 표시 {shown_count}개 촬영 / 유효 원본 {original_count:,}점 / 표시 {len(points):,}점"
        )
        if args.align_table:
            print(
                f"좌표계: 테이블 기준 보정 좌표 / 바닥 Z={scan['support_z_m']} m / 단위: m"
            )
            if args.register:
                print(
                    "Z/기울기를 유지한 XY/yaw 정합입니다. 절대 BASE 위치를 보정한 것은 아닙니다."
                )
            else:
                print(
                    "바닥 높이·기울기만 보정했습니다. 촬영 간 X/Y 위치와 yaw는 추가 정합 대상입니다."
                )
        else:
            print("좌표계: 로봇 BASE / 단위: m")
        print("최소 XYZ:", points.min(axis=0).round(6).tolist())
        print("최대 XYZ:", points.max(axis=0).round(6).tolist())
        if args.registration_report:
            report_path = resolve(args.registration_report)
            if report_path.exists():
                raise ValueError(f"정합 보고서가 이미 있습니다: {report_path}")
        if args.output:
            output = resolve(args.output)
            if output.suffix.lower() != ".ply":
                raise ValueError("출력 파일의 확장자는 .ply여야 합니다.")
            coordinate_frame = (
                "table_aligned_registered"
                if args.register
                else ("table_aligned" if args.align_table else "base")
            )
            header = (
                "ply\nformat ascii 1.0\n"
                + f"comment coordinate_frame {coordinate_frame}\ncomment length_unit m\n"
                f"comment camera_correction {Path(args.camera_correction).name if args.camera_correction else 'none'}\n"
                f"comment robot_removed {str(args.remove_robot).lower()}\n"
                f"comment robot_padding_mm {args.robot_padding_mm if args.robot_padding_mm is not None else 'capture'}\n"
                f"element vertex {len(points)}\n"
                "property float x\nproperty float y\nproperty float z\nend_header"
            )
            with output.open("x", encoding="utf-8") as stream:
                np.savetxt(stream, points, fmt="%.9g", header=header, comments="")
            print(f"PLY 저장: {output}")
        if args.registration_report:
            with report_path.open("x", encoding="utf-8") as stream:
                json.dump(
                    registration, stream, ensure_ascii=False, indent=2, allow_nan=False
                )
            print(f"정합 보고서 저장: {report_path}")
        if args.info:
            return 0

        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.paint_uniform_color([0.2, 0.65, 0.9])
        geometries = [cloud]
        if args.compare and len(removed):
            table = o3d.geometry.PointCloud()
            table.points = o3d.utility.Vector3dVector(removed)
            table.paint_uniform_color([0.55, 0.55, 0.55])
            geometries.append(table)
            print(
                "파랑: 남긴 점 / 회색: 제거 대상 (비교 표시만 하며 출력 PLY에는 포함하지 않음)"
            )
        print("마우스 왼쪽 드래그: 회전 / 휠: 확대·축소 / H: 조작 도움말")
        label = "RAW" if args.raw else "ROI"
        if args.remove_table:
            label += " - TABLE REMOVED"
        if args.align_table:
            label += " - TABLE ALIGNED"
        if args.register:
            label += " - REGISTERED"
        selection = "ALL" if args.all else str(index)
        o3d.visualization.draw_geometries(
            geometries,
            window_name=f"Scan [{selection}] - {label}",
            width=1100,
            height=750,
        )
        return 0
    except ImportError as exc:
        print(f"필요한 라이브러리를 불러오지 못했습니다: {exc}", file=sys.stderr)
        print(
            "프로젝트 .venv에서 python -m pip install open3d 를 실행하세요.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
