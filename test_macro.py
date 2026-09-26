import duckdb

con = duckdb.connect()
con.execute("""
    CREATE MACRO clean_name(t) AS replace(regexp_replace(lower(t), '[^a-z0-9]', '', 'g'), ' ', '');
    CREATE MACRO get_ngrams(t, n) AS list_transform(
        generate_series(1, GREATEST(1::BIGINT, CAST(length(clean_name(t)) - n + 1 AS BIGINT))),
        i -> substring(clean_name(t), CAST(i AS INTEGER), CAST(n AS INTEGER))
    );
""")
print(con.execute("SELECT get_ngrams('Hello World!', 4)").fetchall())
print(con.execute("SELECT get_ngrams('Hi', 4)").fetchall())
print(con.execute("SELECT get_ngrams(NULL, 4)").fetchall())
