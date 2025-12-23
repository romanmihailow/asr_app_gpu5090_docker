from asr_pipeline.db import get_connection

def main():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1")
    print("DB OK, result:", cur.fetchone())
    cur.close()
    conn.close()

if __name__ == "__main__":
    main()
