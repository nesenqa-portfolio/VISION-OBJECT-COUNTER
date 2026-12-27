"""Offline demonstration: synthetic tracks, count events and temporary CSV."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import core


def run_demo():
    """Use the real line counter and history without touching the local data."""
    previous_data = core.DATA
    counter = core.LineCounter((50, 0), (50, 100), confirm=2, deadband=4)
    tracks = [
        (1, "Pieza A", [(20, 30), (25, 30), (75, 30), (80, 30), (20, 30), (25, 30)]),
        (2, "Pieza B", [(25, 60), (20, 60), (75, 60), (80, 60)]),
        (3, "Pieza A", [(20, 110), (25, 110), (75, 110), (80, 110)]),
    ]
    try:
        with TemporaryDirectory(prefix="vision_demo_") as directory:
            core.DATA = Path(directory) / "data"
            for track_id, label, points in tracks:
                for i, point in enumerate(points):
                    counted = counter.update(track_id, point, label, timestamp=i * 0.1)
                    if counted:
                        name, direction = counted
                        core.log_counts("synthetic-demo", "Linea", [(name, 1, track_id, direction)])
            output = Path(directory) / "demo.csv"
            core.export_history(output)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            return dict(counter.totals), rows
    finally:
        core.DATA = previous_data


def main():
    totals, rows = run_demo()
    print("Vision Object Counter | Demo con trayectorias sintéticas")
    for name, quantity in sorted(totals.items()):
        print(f"{name}: {quantity}")
    print(f"Eventos con fecha, ID y dirección registrados: {len(rows)}")
    print("Datos temporales eliminados; no se usaron cámara ni modelo YOLO.")


if __name__ == "__main__":
    main()
