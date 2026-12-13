import polars
from spells.enums import EventType

# 17lands ships a few cards with bad data. Used to give them a real name, set code and bonus-sheet flag back in repair_broken_cards.
BROKEN_17LANDS_CARDS = {
  ("MKM", "Evolutionary Leap"): ("Evolutionary Leap", "ORI", True),
  ("MKM", "Possibility Storm"): ("Possibility Storm", "DGM", True),
}

# MTGJSON has names that differ from the Arena/17lands name (keep the 17lands name, look up metadata under the MTGJSON name).
BROKEN_MTGJSON_CARDS = {
  ("TMT", "Bespoke B?"): ("Bespoke Bō", "TMT", False),
  ("TRK", "All Good Things . . ."): ("All Good Things...", "TRK", False),
}


def filter_basic_lands(df):
  return df.filter(polars.col("name").is_in(["Plains", "Island", "Swamp", "Mountain", "Forest"]).not_())


def sanitize_data_frame(df):
  return df.filter(polars.col("set_code").is_not_null() & (polars.col("set_code").str.len_chars() > 0))


def repair_broken_cards(df, set_code):
  import mtgjson

  entries = [
    (drafted_in, broken_name, name, name, card_set_code, is_bonus_sheet)
    for (drafted_in, broken_name), (name, card_set_code, is_bonus_sheet) in BROKEN_17LANDS_CARDS.items()
  ] + [
    (drafted_in, arena_name, mtgjson_name, arena_name, card_set_code, is_bonus_sheet)
    for (drafted_in, arena_name), (mtgjson_name, card_set_code, is_bonus_sheet) in BROKEN_MTGJSON_CARDS.items()
  ]

  for drafted_in, source_name, mtgjson_name, target_name, card_set_code, is_bonus_sheet in entries:
    if drafted_in != set_code:
      continue

    broken = polars.col("name") == source_name

    if "set_code" in df.columns:
      broken = broken & (polars.col("set_code").is_null() | (polars.col("set_code") == ""))

    if df.filter(broken).is_empty():
      continue

    front = next(card for card in mtgjson.get_set_json(card_set_code)["data"]["cards"]
                 if card["name"] == mtgjson_name and card.get("side") in (None, "a"))

    values = {"name": target_name,
              "set_code": card_set_code,
              "is_bonus_sheet": is_bonus_sheet,
              "rarity": front["rarity"],
              "card_type": " ".join(front.get("types", [])),
              "mana_value": float(front.get("manaValue", 0.0)),
              "mana_cost": front.get("manaCost", "")
    }

    df = df.with_columns(*[polars.when(broken).then(polars.lit(value, dtype=df.schema[column])).otherwise(polars.col(column)).alias(column)
                           for column, value in values.items() if column in df.columns])
  return df


def default_card_population_filter():
  return polars.col("alsa").is_not_null()


def max_packs():
  return 3


def max_picks(event_type):
  return 7 if event_type == EventType.PICK_TWO else 14


def wheel_offset(event_type):
  return 4 if event_type == EventType.PICK_TWO else 8


def wheel_picks(event_type):
  return max_picks(event_type) - wheel_offset(event_type)
