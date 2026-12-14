"""SQLite persistence for EviCarb prototype records, corrections and audit events."""
import sqlite3, json
from pathlib import Path
from datetime import datetime

DB_PATH=Path(__file__).with_name("evicarb.db")

def connect():
    conn=sqlite3.connect(DB_PATH,check_same_thread=False)
    conn.row_factory=sqlite3.Row
    return conn

def init_db():
    with connect() as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS corrections(id INTEGER PRIMARY KEY AUTOINCREMENT, shipment_id TEXT NOT NULL, source TEXT NOT NULL, value REAL NOT NULL, sd REAL NOT NULL, note TEXT, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, entity_id TEXT, details TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS imported_files(id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, rows_imported INTEGER NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, supplier TEXT, pattern TEXT, confirmed INTEGER NOT NULL DEFAULT 0, note TEXT, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS shipment_records(shipment_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL);
        ''')

def add_correction(shipment_id,source,value,sd,note):
    now=datetime.now().isoformat(timespec="seconds")
    with connect() as c:
        c.execute("INSERT INTO corrections(shipment_id,source,value,sd,note,created_at) VALUES(?,?,?,?,?,?)",(shipment_id,source,value,sd,note,now))
        c.execute("INSERT INTO audit(event_type,entity_id,details,created_at) VALUES(?,?,?,?)",("Evidence correction",shipment_id,json.dumps({"source":source,"value":value,"sd":sd,"note":note}),now))

def get_corrections():
    with connect() as c: return [dict(r) for r in c.execute("SELECT * FROM corrections ORDER BY id")]

def get_audit():
    with connect() as c: return [dict(r) for r in c.execute("SELECT * FROM audit ORDER BY id DESC")]

def log_event(event_type,entity_id,details):
    with connect() as c: c.execute("INSERT INTO audit(event_type,entity_id,details,created_at) VALUES(?,?,?,?)",(event_type,entity_id,details,datetime.now().isoformat(timespec="seconds")))

def log_import(filename,count):
    with connect() as c:
        c.execute("INSERT INTO imported_files(filename,rows_imported,created_at) VALUES(?,?,?)",(filename,count,datetime.now().isoformat(timespec="seconds")))
        c.execute("INSERT INTO audit(event_type,entity_id,details,created_at) VALUES(?,?,?,?)",("File import",filename,f"Imported {count} shipment rows",datetime.now().isoformat(timespec="seconds")))

def get_imports():
    with connect() as c: return [dict(r) for r in c.execute("SELECT * FROM imported_files ORDER BY id DESC")]

def add_feedback(supplier,pattern,confirmed,note):
    with connect() as c: c.execute("INSERT INTO feedback(supplier,pattern,confirmed,note,created_at) VALUES(?,?,?,?,?)",(supplier,pattern,int(confirmed),note,datetime.now().isoformat(timespec="seconds")))

def get_feedback():
    with connect() as c: return [dict(r) for r in c.execute("SELECT * FROM feedback ORDER BY id DESC")]


def save_shipments(shipments):
    now=datetime.now().isoformat(timespec="seconds")
    with connect() as c:
        c.execute("DELETE FROM shipment_records")
        c.executemany("INSERT INTO shipment_records(shipment_id,payload,updated_at) VALUES(?,?,?)",[(s["shipment_id"],json.dumps(s),now) for s in shipments])
        c.execute("INSERT INTO audit(event_type,entity_id,details,created_at) VALUES(?,?,?,?)",("Shipment dataset saved","portfolio",f"Persisted {len(shipments)} shipment records",now))

def load_shipments():
    with connect() as c:
        rows=c.execute("SELECT payload FROM shipment_records ORDER BY shipment_id").fetchall()
    return [json.loads(r["payload"]) for r in rows]

def clear_shipments():
    with connect() as c: c.execute("DELETE FROM shipment_records")
