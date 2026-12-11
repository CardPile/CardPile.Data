import numpy
import polars
import spells.cache
from spells.enums import EventType

import card_curves
import utils


def wheel_counts(curves, set_code, event_type):
  packs = utils.max_packs()
  picks = utils.max_picks(event_type)
  offset = utils.wheel_offset(event_type)
  wpicks = utils.wheel_picks(event_type)
  n = curves.height

  broken_names = {(drafted_in, name): broken for (drafted_in, broken), (name, _, _) in utils.BROKEN_17LANDS_CARDS.items()}
  raw_names = [broken_names.get((set_code, name), name) for name in curves["name"]]
  pack_cols = [f"pack_card_{name}" for name in raw_names]
  assert len(set(raw_names)) == n, f"{set_code}: two cards share one 17lands log column"

  path = spells.cache.data_file_path(set_code, "draft", event_type)
  logs = polars.scan_parquet(path)
  schema_names = set(logs.collect_schema().names())

  missing = sorted(set(pack_cols) - schema_names)
  assert not missing, f"{set_code}: no column in {path} for {missing[:5]}"

  pick_cols = ["pick", "pick_2"] if event_type == EventType.PICK_TWO else ["pick"]
  missing_picks = [col for col in pick_cols if col not in schema_names]
  assert not missing_picks, f"{set_code}: missing pick column(s) {missing_picks} in {path}"

  infer_p1p1 = set_code in card_curves.missing_p1p1_sets()
  pool_cols = [f"pool_{name}" for name in raw_names]
  if infer_p1p1:
    missing_pool = sorted(set(pool_cols) - schema_names)
    assert not missing_pool, f"{set_code}: no pool column in {path} for {missing_pool[:5]}"

  name_to_idx = {name: i for i, name in enumerate(raw_names)}
  wheel_passed = numpy.zeros((n, packs, wpicks), dtype=numpy.int64)
  wheel_hit = numpy.zeros((n, packs, wpicks), dtype=numpy.int64)
  wheel_pack_cols = [f"{col}__wheel" for col in pack_cols]

  for pack in range(packs):
    rows = (logs.filter((polars.col("pack_number") == pack)
                        & ((polars.col("pick_number") < wpicks)
                           | ((polars.col("pick_number") >= offset) & (polars.col("pick_number") < picks))))
                .select("draft_id", "pick_number", *pick_cols, *[polars.col(col).fill_null(0) for col in pack_cols])
                .collect())

    for k in range(wpicks):
      at_kw = rows.filter(polars.col("pick_number") == k + offset).select("draft_id", *pack_cols).unique(subset=["draft_id"])
      if at_kw.is_empty():
        # 13-card formats have no 14th pick
        continue

      if pack == 0 and k == 0 and infer_p1p1:
        p1p2 = (logs.filter((polars.col("pack_number") == 0) & (polars.col("pick_number") == 1))
                    .select("draft_id", *[polars.col(col).fill_null(0) for col in pool_cols])
                    .collect()
                    .unique(subset=["draft_id"]))
        joined = p1p2.join(at_kw, on="draft_id", how="inner")
        if joined.is_empty():
          continue

        n_packs_p2p1 = logs.filter((polars.col("pack_number") == 1) & (polars.col("pick_number") == 0)).select(polars.len()).collect().item()
        assert n_packs_p2p1 > 0, f"{set_code}: no P2P1 rows found to infer P1P1 wheel counts"

        opened = joined.height * (curves["anchor_P2P1"].to_numpy().astype(numpy.float64) / n_packs_p2p1)
        picked = joined.select([polars.col(col).cast(polars.Int64).sum() for col in pool_cols]).to_numpy().ravel()
        wheeled = joined.select([polars.col(col).cast(polars.Int64).sum() for col in pack_cols]).to_numpy().ravel()
        passed = numpy.maximum(numpy.rint(opened - picked).astype(numpy.int64), wheeled)

        safe_passed = numpy.maximum(passed, 1)
        p = wheeled / safe_passed
        q_floor = 1.0 / numpy.sqrt(safe_passed)
        n_eff = numpy.where(passed > 0, passed / (1.0 + p * opened / (numpy.maximum(1.0 - p, q_floor) * safe_passed)), 0.0)
        eff_passed = numpy.where(passed > 0, numpy.maximum(numpy.rint(n_eff).astype(numpy.int64), 1), 0)
        eff_hit = numpy.minimum(numpy.rint(p * eff_passed).astype(numpy.int64), eff_passed)

        wheel_passed[:, 0, 0] = eff_passed
        wheel_hit[:, 0, 0] = eff_hit
        continue

      at_k = rows.filter(polars.col("pick_number") == k).select("draft_id", *pick_cols, *pack_cols).unique(subset=["draft_id"])
      if at_k.is_empty():
        continue

      joined = at_k.join(at_kw, on="draft_id", how="inner", suffix="__wheel")
      if joined.is_empty():
        continue

      passed = joined.select(pack_cols).to_numpy().astype(numpy.int16, copy=True)
      row_idx = numpy.arange(joined.height)
      for pick_col in pick_cols:
        picked_idx = joined[pick_col].replace_strict(name_to_idx, default=-1, return_dtype=polars.Int32).to_numpy()
        valid = picked_idx >= 0
        passed[row_idx[valid], picked_idx[valid]] -= 1

      numpy.maximum(passed, 0, out=passed)
      wheeled = numpy.minimum(joined.select(wheel_pack_cols).to_numpy().astype(numpy.int16), passed)

      wheel_passed[:, pack, k] = passed.sum(axis=0, dtype=numpy.int64)
      wheel_hit[:, pack, k] = wheeled.sum(axis=0, dtype=numpy.int64)

    del rows

  return wheel_passed, wheel_hit
