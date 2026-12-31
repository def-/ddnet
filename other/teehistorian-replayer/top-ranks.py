#!/usr/bin/env python3
# Dumps the top solo and team ranks of every map as a jsonl manifest for the
# teehistorian rank demo pre-generation (pregen.py on the archive host). More
# candidates than wanted ranks are dumped: recordings older than the archive
# or from a server that was not recording are gone, so pregen walks down the
# list until a rank can be converted. Runs on the database host.
#
# Usage: top-ranks.py > top-ranks.jsonl

import argparse
import json
import sys
from zoneinfo import ZoneInfo

import MySQLdb

TZ = ZoneInfo("Europe/Berlin")

parser = argparse.ArgumentParser()
parser.add_argument("--candidates", type=int, default=50,
    help="rank rows dumped per map and kind, pregen walks down them while recordings are missing")
parser.add_argument("--min-age-days", type=int, default=14,
    help="skip finishes younger than this: a fresh rank can still turn out to be cheated and be deleted")
parser.add_argument("--maps", nargs="+", help="only these maps (default: every map with a page)")
parser.add_argument("--runs", nargs="+", metavar="UUID=TIME",
    help="dump these runs instead of the top ranks, for a rank a report links that is too far down the "
        "map to be published. Deleted ranks are found too, which is what a report is usually about.")
args = parser.parse_args()


def epoch(timestamp):
    return int(timestamp.replace(tzinfo=TZ).timestamp())


def old_names(cur, name, depth=0):
    """The names a player had before, from the renames moderators did, so
    that a run is found in the recording under the name it was played
    under. A rename can rename a name that was itself renamed."""
    cur.execute("SELECT OldName FROM record_rename WHERE Name = %s", (name,))
    names = []
    for (old,) in cur.fetchall():
        if old != name and old not in names:
            names.append(old)
            if depth < 3:
                names += [older for older in old_names(cur, old, depth + 1) if older not in names]
    return names


def rank_of(time, times):
    """The rank a time has in a sorted list, ties share the better rank."""
    return 1 + sum(1 for other in times if other < time)


def solo_ranks(cur, map_name):
    # (Map, Time, Name) covers the ordering, so this reads the first rows of
    # the index and nothing else
    cur.execute("SELECT Name, Time, Timestamp, GameID FROM record_race WHERE Map = %s "
        "AND Timestamp <= NOW() - INTERVAL %s DAY ORDER BY Time LIMIT %s",
        (map_name, args.min_age_days, args.candidates))
    rows = cur.fetchall()
    if not rows:
        return []
    cur.execute("SELECT Time FROM record_race WHERE Map = %s AND Time < %s", (map_name, rows[-1][1]))
    times = [time for (time,) in cur.fetchall()]
    return [{"kind": "solo", "map": map_name, "names": [name], "time": str(time), "ts": epoch(timestamp),
        "uuid": game_id, "rank": rank_of(time, times)}
        for name, time, timestamp, game_id in rows if game_id]


def team_ranks(cur, map_name):
    # The rows of one team run share an ID, and all of them carry the same
    # time and game
    cur.execute("SELECT MIN(Time), MIN(Timestamp), MIN(GameID), GROUP_CONCAT(Name SEPARATOR 0x09) "
        "FROM record_teamrace WHERE Map = %s AND Timestamp <= NOW() - INTERVAL %s DAY "
        "GROUP BY ID ORDER BY MIN(Time) LIMIT %s",
        (map_name, args.min_age_days, args.candidates))
    rows = cur.fetchall()
    if not rows:
        return []
    cur.execute("SELECT MIN(Time) FROM record_teamrace WHERE Map = %s AND Time < %s GROUP BY ID",
        (map_name, rows[-1][0]))
    times = [time for (time,) in cur.fetchall()]
    ranks = []
    for time, timestamp, game_id, names in rows:
        if isinstance(names, bytes):
            names = names.decode()
        names = sorted(names.split("\t"))
        # A team of one is the same run as the solo rank, and the tool would
        # produce the same demo twice
        if not game_id or len(names) < 2:
            continue
        rank = {"kind": "team", "map": map_name, "names": names, "time": str(time), "ts": epoch(timestamp),
            "uuid": game_id, "rank": rank_of(time, times)}
        # Servers of 2018 to 2020 saved some team ranks under the game id of
        # an earlier map load (3 % of them), the members' own rows carry the
        # id of the recording the run is in. The rank pages key the run by
        # the team row's id, so that stays the uuid
        cur.execute("SELECT GameID, COUNT(*) FROM record_race WHERE Map = %s AND Time BETWEEN %s AND %s "
            "AND Timestamp = %s AND GameID IS NOT NULL AND GameID != '' GROUP BY GameID ORDER BY 2 DESC LIMIT 1",
            (map_name, time - 0.005, time + 0.005, timestamp))
        row = cur.fetchone()
        if row and row[0] != game_id:
            rank["recording"] = row[0]
        ranks.append(rank)
    return ranks


def named_runs(cur, wanted):
    """The runs a report names, by game uuid and time. A rank that was deleted
    is exactly the one a moderator wants to watch, so the deleted tables are
    searched as well, and the entry is marked so that the pre-generation makes
    its demo whatever rank the run holds."""
    for spec in wanted:
        game, _, time_str = spec.partition("=")
        try:
            time = float(time_str)
        except ValueError:
            sys.exit(f"--runs takes <game uuid>=<time>, not {spec!r}")
        for kind, table in (("team", "record_teamrace"), ("solo", "record_race"),
                ("team", "record_teamrace_deleted"), ("solo", "record_race_deleted")):
            cur.execute(f"SELECT Map, Name, Time, Timestamp FROM {table} "
                "WHERE GameID = %s AND Time BETWEEN %s AND %s", (game, time - 0.005, time + 0.005))
            rows = cur.fetchall()
            if not rows:
                continue
            names = sorted({row[1] for row in rows})
            if kind == "team" and len(names) < 2:
                continue
            yield {"kind": kind, "map": rows[0][0], "names": names, "time": str(rows[0][2]),
                "ts": epoch(rows[0][3]), "uuid": game, "rank": 0, "extra": True}
            break
        else:
            print(f"{game} at {time} is in no rank table", file=sys.stderr)


def connect():
    """The sync on the archive host runs this over ssh as the user the web
    scripts run as, which has its own connection; a run as root (the nightly
    cron) falls back to the local maintenance account."""
    sys.path.insert(0, "/home/teeworlds/servers/scripts")
    try:
        from mysql import mysqlConnect
    except ImportError:
        return MySQLdb.connect(read_default_file="/etc/mysql/debian.cnf", db="teeworlds", charset="utf8mb4")
    return mysqlConnect()


def main():
    conn = connect()
    cur = conn.cursor()
    # The global cap would kill the per-map queries on the largest maps
    cur.execute("SET SESSION max_statement_time=0")
    # The default of 1024 bytes silently truncates the roster of a large team
    cur.execute("SET SESSION group_concat_max_len = 1000000")

    if args.runs:
        count = 0
        for entry in named_runs(cur, args.runs):
            for name in entry["names"]:
                renamed = old_names(cur, name)
                if renamed:
                    entry.setdefault("aliases", {})[name] = renamed
            print(json.dumps(entry, ensure_ascii=False))
            count += 1
        print(f"{count} of {len(args.runs)} named runs found", file=sys.stderr)
        return

    if args.maps:
        maps = args.maps
    else:
        cur.execute("SELECT Map FROM record_maps ORDER BY Map")
        maps = [row[0] for row in cur.fetchall()]

    count = 0
    aliases = {}
    for map_name in maps:
        # Team ranks first, they are the more interesting replays
        for entry in team_ranks(cur, map_name) + solo_ranks(cur, map_name):
            for name in entry["names"]:
                if name not in aliases:
                    aliases[name] = old_names(cur, name)
            renamed = {name: aliases[name] for name in entry["names"] if aliases[name]}
            if renamed:
                entry["aliases"] = renamed
            print(json.dumps(entry, ensure_ascii=False))
            count += 1
    print(f"{count} rank candidates over {len(maps)} maps", file=sys.stderr)


if __name__ == "__main__":
    main()
