import sqlite3
class Memory:
    def __init__(self,path='agent/memory.sqlite'):
        self.path=path
        with sqlite3.connect(path) as db: db.execute('CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, commit_id TEXT NOT NULL, note TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)')
    def add_verified(self,commit_id,note):
        with sqlite3.connect(self.path) as db: db.execute('INSERT INTO notes(commit_id,note) VALUES (?,?)',(commit_id,note))
    def search(self,term):
        with sqlite3.connect(self.path) as db: return db.execute('SELECT commit_id,note FROM notes WHERE instr(lower(note),lower(?))>0 ORDER BY id DESC LIMIT 20',(term,)).fetchall()
