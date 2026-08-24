"""Export the 2017--2025 global 0.05-degree AlphaEarth data sequentially."""

import argparse
import time

import ee

from download_alphaearth_005deg import (
    export_to_drive,
    initialize_earth_engine,
    list_available_years,
    wait_for_task,
)


YEARS = range(2017, 2026)
PROJECT = "vital-effort-488617-c2"
FOLDER = "Climate_Data_Exports"
MAX_ATTEMPTS = 3
POLL_SECONDS = 300


def export_description(year: int) -> str:
    return f"AlphaEarth_64D_{year}_0p05deg_mean"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--folder", default=FOLDER)
    parser.add_argument("--authenticate", action="store_true")
    args = parser.parse_args()

    initialize_earth_engine(args.project, authenticate=args.authenticate)

    while True:
        statuses = [task.status() for task in ee.batch.Task.list()]
        active = [
            status
            for status in statuses
            if status.get("state") in {"READY", "RUNNING", "CANCEL_REQUESTED"}
            and status.get("description", "").startswith("AlphaEarth_64D_")
        ]
        if not active:
            break
        print("Waiting for previous tasks to stop:", [item.get("description") for item in active])
        time.sleep(POLL_SECONDS)

    available = set(list_available_years())
    completed = {
        status.get("description")
        for status in statuses
        if status.get("state") == "COMPLETED"
    }

    for year in YEARS:
        description = export_description(year)
        if year not in available:
            print(f"Skip {year}: not available in the collection")
            continue
        if description in completed:
            print(f"Skip {year}: already completed")
            continue

        for attempt in range(1, MAX_ATTEMPTS + 1):
            task = export_to_drive(year, folder=args.folder)
            print(f"Submitted {year} (attempt {attempt}/{MAX_ATTEMPTS}): {task.id}")
            try:
                wait_for_task(task, poll_seconds=POLL_SECONDS)
            except RuntimeError as error:
                print(error)
                if attempt == MAX_ATTEMPTS:
                    raise
            else:
                print(f"Completed {year}")
                break

    print("All available years completed.")


if __name__ == "__main__":
    main()
