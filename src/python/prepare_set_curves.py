import argparse
import datetime
import functools
import hashlib
import json
import os
import pathlib
import subprocess

import numpy
import polars
import requests
import spells
from spells import cards, external
from spells.cache import EventType
from spells.enums import View

import card_curve_noise
import card_curves
import card_frequencies
import card_wheel
import mtgjson
import utils

OUTPUT_DIR = "set_curve_data"
KEY = ["name", "set_code", "is_bonus_sheet"]

# Each draft type's key in manifest.json and the subdirectory of its <set>.parquet files
DRAFT_TYPE_NAMES = {
  EventType.PREMIER: "premier",
  EventType.TRADITIONAL: "traditional",
  EventType.PICK_TWO: "pick-2",
}


def card_stats(set_code, event_type):
  df = spells.summon(set_code,
                     columns=[spells.ColName.SET_CODE, spells.ColName.IS_BONUS_SHEET, spells.ColName.ALSA],
                     event_type=event_type)
  df = utils.repair_broken_cards(df, set_code)
  df = utils.filter_basic_lands(df)
  df = utils.sanitize_data_frame(df)
  return df


def set_curves(set_code, event_type):
  counts = card_curves.pick_count_frames(set_code, event_type)
  every_card = polars.concat([card_stats(set_code, event_type), *counts], how="align_left")

  pooled = card_curves.with_card_curves(every_card, set_code, event_type)
  curves = pooled.filter(utils.default_card_population_filter())
  cleaned = card_curves.pick_counts(curves, event_type)

  first = cleaned[..., :1]
  with numpy.errstate(divide="ignore", invalid="ignore"):
    shares = numpy.where(first > 0, cleaned / first, numpy.nan)

  point, replicates, _ = card_curve_noise.replicate_curves(pooled, every_card, set_code, event_type, keep=curves)
  _, _, share_sd = card_curve_noise.curve_sigmas(point, replicates)
  wheel_passed, wheel_hit = card_wheel.wheel_counts(curves, set_code, event_type)

  packs, picks = range(1, utils.max_packs() + 1), range(1, utils.max_picks(event_type) + 1)
  wpicks = range(1, utils.wheel_picks(event_type) + 1)
  return curves.select(KEY).with_columns(
    *[polars.Series(f"P{p}P1", cleaned[:, p - 1, 0]) for p in packs],
    *[polars.Series(f"P{p}P{k}N", shares[:, p - 1, k - 1]).fill_nan(None) for p in packs for k in picks],
    *[polars.Series(f"sigma_P{p}P{k}N", share_sd[:, p - 1, k - 1]) for p in packs for k in picks[1:]],
    *[polars.Series(f"wheel_passed_P{p}P{k}", wheel_passed[:, p - 1, k - 1], dtype=polars.Int32) for p in packs for k in wpicks],
    *[polars.Series(f"wheel_hit_P{p}P{k}", wheel_hit[:, p - 1, k - 1], dtype=polars.Int32) for p in packs for k in wpicks],
  ).sort(KEY)


@functools.cache
def get_set_etag(url):
  response = requests.head(url, timeout=60)
  response.raise_for_status()
  return response.headers["ETag"].strip('"')


def get_accepted_event_types(event_type):
  if event_type == EventType.PREMIER:
    return [EventType.PREMIER, EventType.PREMIER_COMBINED]
  return [event_type]

@functools.cache
def get_public_datasets(event_type):
    url = "https://www.17lands.com/api/public_datasets"
    cutoff = datetime.datetime(2024, 2, 9)

    print(f"Fetching public dataset list from {url}")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    data = json.loads(response.content)

    accepted_event_types = get_accepted_event_types(event_type)

    result = {}
    for entry in data:
      set_code = entry['expansion']
      set_type = entry['event_type']
      last_updated = datetime.datetime.strptime(entry['last_updated'], "%Y-%m-%d")

      if set_code == "Powered Cube":
        # Special case for Powered Cube
        continue

      if set_code == "PIO":
        # Special case for PIO
        continue

      if set_type not in accepted_event_types:
        continue

      if last_updated <= cutoff:
        continue

      if set_code in result and set_type != EventType.PREMIER_COMBINED:
        continue

      result[set_code] = (get_set_etag(entry['urls']['draft']), EventType(set_type))

    return result


def draft_type_dir(output_dir, event_type):
  return output_dir / DRAFT_TYPE_NAMES[event_type]


def read_manifest(output_dir):
  file_path = output_dir / "manifest.json"

  if not file_path.is_file():
    return {}

  with open(file_path, "r", encoding="utf-8") as file:
    return json.load(file)


def load_manifest(output_dir, event_type):
  result = {}
  for entry in read_manifest(output_dir).get(DRAFT_TYPE_NAMES[event_type], []):
    set_code = entry['set_code']
    etag = entry['etag']
    digest = entry['digest']
    result[set_code] = (etag, digest)

  return result


def filter_valid_datasets(public_datasets, manifest_datasets):
  removed_sets = {k: manifest_datasets[k] for k in manifest_datasets if k not in public_datasets}

  common_sets = public_datasets.keys() & manifest_datasets.keys()
  up_to_date_sets = {k: manifest_datasets[k] for k in common_sets if manifest_datasets[k][0] == public_datasets[k][0]}

  not_up_to_date_sets = {k: (public_datasets[k][0], public_datasets[k][1], manifest_datasets[k][1]) for k in common_sets if manifest_datasets[k][0] != public_datasets[k][0]}
  new_sets = {k: (public_datasets[k][0], public_datasets[k][1], 0) for k in public_datasets if k not in manifest_datasets}

  return (new_sets | not_up_to_date_sets, up_to_date_sets, removed_sets)


def repair_card_file(set_code):
  path = spells.cache.data_file_path(set_code, View.CARD)
  card_file = polars.read_parquet(path)
  unknown = card_file.filter(polars.col("set_code") == "")["name"]
  if unknown.is_empty():
    return

  oracle_names = {}
  for code in card_frequencies.draft_booster(mtgjson.get_set_json(set_code))["sourceSetCodes"]:
    for card in mtgjson.get_set_json(code)["data"]["cards"]:
      printed_name = card.get("facePrintedName") or card.get("printedName")
      if printed_name:
        oracle_names.setdefault(printed_name, card.get("faceName") or card["name"])

  printed = unknown.filter(unknown.is_in(list(oracle_names)))
  if printed.is_empty():
    return

  found = cards.card_df(set_code, [oracle_names[name] for name in printed]).with_columns(printed)
  card_file.update(found, on="name").write_parquet(path)


def download_set(set_code, event_type):
  external.download_data_set(set_code, View.DRAFT, event_type=event_type)
  cards.write_card_file(set_code, cards.names_from_parquet(set_code, event_type))
  repair_card_file(set_code)


def check_set_curves(frame, set_code, event_type):
  packs, picks = range(1, utils.max_packs() + 1), range(1, utils.max_picks(event_type) + 1)
  values = frame.drop(KEY).to_numpy().astype(float)
  assert numpy.isfinite(values).all(), f"{set_code}: missing or infinite values"
  assert (frame.select([f"P{p}P1" for p in packs]).to_numpy() > 0).all(), f"{set_code}: a card with no pick-1 copies"

  shares = numpy.stack([frame.select([f"P{p}P{k}N" for k in picks]).to_numpy() for p in packs], axis=1)
  assert (numpy.abs(shares[..., 0] - 1) < 1e-9).all() and (shares >= 0).all() and (numpy.diff(shares, axis=-1) <= 1e-9).all(), f"{set_code}: shares that do not start at 1 and fall"

  wpicks = range(1, utils.wheel_picks(event_type) + 1)
  wheel_passed = numpy.stack([frame.select([f"wheel_passed_P{p}P{k}" for k in wpicks]).to_numpy() for p in packs], axis=1)
  wheel_hit = numpy.stack([frame.select([f"wheel_hit_P{p}P{k}" for k in wpicks]).to_numpy() for p in packs], axis=1)
  assert (wheel_hit >= 0).all() and (wheel_hit <= wheel_passed).all(), f"{set_code}: wheel hits outside [0, wheel_passed]"


def report_up_to_date_sets(sets, event_type):
  for set_code in sets:
    print(f"Skipping up-to-date set {set_code} for event type {event_type}")


def fetch_sets(output_dir, sets, event_type):
  if len(sets) == 0:
    return {}

  result = {}
  for set_code, (etag, set_event_type, _) in sets.items():
    print(f"Fetching {set_event_type} ({event_type}) data for set {set_code}")

    download_set(set_code, set_event_type)

    print(f"Calculating {set_event_type} ({event_type}) curves for {set_code}")
    frame = set_curves(set_code, set_event_type)

    check_set_curves(frame, set_code, set_event_type)

    frame_path = draft_type_dir(output_dir, event_type) / f"{set_code}.parquet"
    frame.write_parquet(frame_path)

    with open(frame_path, "rb") as f:
      digest = hashlib.file_digest(f, "sha256").hexdigest()

    print(f"Removing data for set {set_code}")
    try:
      proces_result = subprocess.run(["spells", "remove", "--yes", set_code], capture_output=True, text=True, check=True)
      print(proces_result.stdout)
    except subprocess.CalledProcessError as e:
      print(f"'spells remove' command failed with exit code {e.returncode}")
      print(f"Error message: {e.stderr}")

    print(f"Data for set {set_code} ready with ETag {etag} and digest {digest}")

    result[set_code] = (etag, digest)

  return result


def remove_sets(output_dir, sets, event_type):
  for set_code in sets:
    print(f"Removing {event_type} data for set {set_code}")

    frame_path = draft_type_dir(output_dir, event_type) / f"{set_code}.parquet"
    frame_path.unlink()


def write_manifest(output_dir, sets, event_type):
  manifest = read_manifest(output_dir)

  data = []

  for (set_code, (etag, digest)) in sets.items():
    set_data = {}
    set_data['set_code'] = set_code
    set_data['etag'] = etag
    set_data['digest'] = digest
    data.append(set_data)

  data.sort(key=lambda s: s['set_code'])
  manifest[DRAFT_TYPE_NAMES[event_type]] = data

  file_path = output_dir / "manifest.json"
  with open(file_path, "w", encoding="utf-8") as file:
    json.dump(manifest, file, indent=4, ensure_ascii=False)


def main():
  parser = argparse.ArgumentParser(description="Check if any expansion datasets have been updated and recompute their card decay curves.")
  parser.add_argument("output_dir", type=pathlib.Path, help="Output directory")
  parser.add_argument("--event-type", type=EventType, choices=list(DRAFT_TYPE_NAMES), default=EventType.PREMIER,
                      help="The draft type to compute the curves of (default: %(default)s)")
  args = parser.parse_args()
  event_type = args.event_type

  os.makedirs(draft_type_dir(args.output_dir, event_type), exist_ok=True)

  public_datasets = get_public_datasets(event_type)

  manifest_datasets = load_manifest(args.output_dir, event_type)

  (not_up_to_date_sets, up_to_date_sets, removed_sets) = filter_valid_datasets(public_datasets, manifest_datasets)

  report_up_to_date_sets(up_to_date_sets, event_type)

  not_up_to_date_sets = fetch_sets(args.output_dir, not_up_to_date_sets, event_type)

  remove_sets(args.output_dir, removed_sets, event_type)

  write_manifest(args.output_dir, not_up_to_date_sets | up_to_date_sets, event_type)


if __name__ == "__main__":
  main()
