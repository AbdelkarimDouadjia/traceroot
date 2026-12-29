"""The gateway must run every clause the caller wrote, or refuse the query.

sqlglot keeps one slot per clause, so a clause written twice overwrites the first one
without an error. ClickHouse has one legitimate repeat, ``LIMIT n BY columns`` followed
by a plain ``LIMIT``, which the gateway used to run without the ``LIMIT n BY``.
``tests/integration/test_sql_gateway_clickhouse.py`` checks the rows the same queries
return from a real ClickHouse.
"""

import pytest

from rest.services.sql.errors import SqlValidationError
from rest.services.sql.rewriter import scope_and_render
from rest.services.sql.service import _placeholder_names
from rest.services.sql.validator import validate

PID = "proj_a"


def _rendered(sql: str) -> str:
    return scope_and_render(sql, PID)[0]


class TestLimitBy:
    @pytest.mark.parametrize(
        "written, expected",
        [
            ("LIMIT 2 BY trace_id", "LIMIT 2 BY trace_id"),
            ("LIMIT 2 BY trace_id LIMIT 7", "LIMIT 2 BY trace_id LIMIT 7"),
            ("LIMIT 2 BY trace_id, name LIMIT 7", "LIMIT 2 BY trace_id, name LIMIT 7"),
            # `LIMIT n OFFSET m BY x` and `LIMIT m, n BY x` are the same clause.
            ("LIMIT 1, 2 BY trace_id LIMIT 7", "LIMIT 1, 2 BY trace_id LIMIT 7"),
            ("LIMIT 2 OFFSET 1 BY trace_id LIMIT 7", "LIMIT 1, 2 BY trace_id LIMIT 7"),
            ("LIMIT 2 OFFSET 1 BY trace_id", "LIMIT 1, 2 BY trace_id"),
            # The second LIMIT keeps an offset of its own.
            (
                "LIMIT 2 BY trace_id LIMIT 7 OFFSET 3",
                "LIMIT 2 BY trace_id LIMIT 7 OFFSET 3",
            ),
            (
                "LIMIT 1, 2 BY trace_id LIMIT 3, 7",
                "LIMIT 1, 2 BY trace_id LIMIT 7 OFFSET 3",
            ),
        ],
    )
    def test_both_limits_reach_clickhouse(self, written: str, expected: str) -> None:
        sql = _rendered(f"SELECT span_id FROM spans ORDER BY duration_ms DESC {written}")
        assert sql.endswith(f"ORDER BY duration_ms DESC {expected}")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT span_id FROM (SELECT span_id FROM spans LIMIT 2 BY trace_id LIMIT 7) AS d",
            "WITH d AS (SELECT span_id FROM spans LIMIT 2 BY trace_id LIMIT 7) SELECT * FROM d",
            "SELECT trace_id FROM traces WHERE trace_id IN "
            "(SELECT trace_id FROM spans LIMIT 2 BY trace_id LIMIT 7)",
            "SELECT span_id FROM spans LIMIT 2 BY trace_id LIMIT 7 UNION ALL "
            "SELECT span_id FROM spans",
            "SELECT span_id FROM spans UNION ALL "
            "SELECT span_id FROM spans LIMIT 2 BY trace_id LIMIT 7",
        ],
        ids=["derived table", "CTE", "IN subquery", "first UNION arm", "last UNION arm"],
    )
    def test_both_limits_survive_in_a_nested_query(self, sql: str) -> None:
        assert "LIMIT 2 BY trace_id LIMIT 7" in _rendered(sql)

    def test_a_nested_query_does_not_use_up_the_outer_limit(self) -> None:
        sql = _rendered(
            "SELECT span_id FROM spans WHERE trace_id IN (SELECT trace_id FROM traces LIMIT 3) "
            "LIMIT 2 BY trace_id LIMIT 7"
        )
        assert "LIMIT 3)" in sql
        assert sql.endswith("LIMIT 2 BY trace_id LIMIT 7")

    @pytest.mark.parametrize("column", ["project_id", "spans.project_id"])
    def test_the_columns_are_checked_like_any_other(self, column: str) -> None:
        with pytest.raises(SqlValidationError, match="restricted column"):
            validate(f"SELECT span_id FROM spans LIMIT 2 BY {column} LIMIT 7")

    def test_the_functions_are_checked_like_any_other(self) -> None:
        with pytest.raises(SqlValidationError, match="blocked by the security policy"):
            validate("SELECT span_id FROM spans LIMIT 2 BY sleep(3) LIMIT 7")

    def test_a_table_in_it_is_scoped_like_any_other(self) -> None:
        sql = _rendered("SELECT span_id FROM spans LIMIT 1 BY (SELECT count() FROM traces) LIMIT 7")
        assert (
            "LIMIT 1 BY (SELECT count() FROM traces_public_v1(project_id = {scope_project_id: String}"
            in sql
        )

    def test_a_parameter_in_it_counts_as_the_caller_s(self) -> None:
        sql = "SELECT span_id FROM spans LIMIT {per_trace:UInt8} BY trace_id LIMIT 7"
        assert _placeholder_names(sql) == {"per_trace"}


class TestRepeatedClause:
    @pytest.mark.parametrize(
        "clauses, repeat, rest",
        [
            ("WHERE status = 'ERROR'", "WHERE", "span_kind = 'LLM'"),
            ("GROUP BY name", "GROUP BY", "model_name"),
            ("GROUP BY name HAVING count() > 1", "HAVING", "count() > 2"),
            ("ORDER BY name", "ORDER BY", "model_name"),
            ("LIMIT 5", "LIMIT", "7"),
            ("LIMIT 5 OFFSET 1", "OFFSET", "2"),
            # `LIMIT 1, 5` already gives an offset.
            ("LIMIT 1, 5", "OFFSET", "2"),
            ("LIMIT 1 BY name", "LIMIT", "2 BY model_name LIMIT 7"),
            # ClickHouse takes LIMIT BY only before the plain LIMIT.
            ("LIMIT 7", "LIMIT", "2 BY trace_id"),
            ("OFFSET 3", "LIMIT", "2 BY trace_id"),
        ],
    )
    def test_it_is_refused_with_its_position(self, clauses: str, repeat: str, rest: str) -> None:
        upto_repeat = f"SELECT name FROM spans {clauses} {repeat}"
        with pytest.raises(SqlValidationError) as exc:
            validate(f"{upto_repeat} {rest}")
        # The column is where the keyword ends, as in every parse error.
        assert str(exc.value).endswith(f"near line 1, column {len(upto_repeat)}")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT name FROM spans WHERE status = 'ERROR' LIMIT 1 "
            "UNION ALL SELECT name FROM spans WHERE status = 'OK' LIMIT 1",
            "SELECT name FROM (SELECT name FROM spans WHERE status = 'ERROR' LIMIT 5) AS d "
            "WHERE name IN (SELECT name FROM traces WHERE name != '' LIMIT 5) LIMIT 5",
            "(SELECT name FROM spans ORDER BY name LIMIT 5) ORDER BY name LIMIT 5",
        ],
        ids=["UNION arms", "nested queries", "around a parenthesised query"],
    )
    def test_the_same_clause_in_another_query_is_not_a_repeat(self, sql: str) -> None:
        validate(sql)


class TestJoins:
    """The words before ``JOIN`` mean what they mean in ClickHouse."""

    @pytest.mark.parametrize(
        "written, sent",
        [
            ("INNER ANY JOIN", "ANY JOIN"),
            ("ANY INNER JOIN", "ANY JOIN"),
            ("INNER ASOF JOIN", "ASOF JOIN"),
            ("ALL JOIN", "ALL JOIN"),
            ("INNER ALL JOIN", "ALL JOIN"),
            ("ALL INNER JOIN", "ALL JOIN"),
            ("LEFT ALL JOIN", "LEFT ALL JOIN"),
            ("ALL LEFT JOIN", "LEFT ALL JOIN"),
            ("LEFT ANY OUTER JOIN", "LEFT ANY JOIN"),
            ("ANY RIGHT OUTER JOIN", "RIGHT ANY JOIN"),
            ("LEFT SEMI OUTER JOIN", "LEFT SEMI JOIN"),
            ("GLOBAL ALL FULL OUTER JOIN", "GLOBAL FULL ALL JOIN"),
            # The ones sqlglot reads by itself.
            ("JOIN", "JOIN"),
            ("INNER JOIN", "INNER JOIN"),
            ("LEFT OUTER JOIN", "LEFT OUTER JOIN"),
            ("ANTI LEFT JOIN", "LEFT ANTI JOIN"),
        ],
    )
    @pytest.mark.parametrize("left, right", [("t", "s"), ("traces", "spans")])
    def test_every_word_order_is_read(self, written: str, sent: str, left: str, right: str) -> None:
        tables = {"t": "traces AS t", "s": "spans AS s"}
        sql = _rendered(
            f"SELECT count() FROM {tables.get(left, left)} {written} {tables.get(right, right)} "
            f"ON {left}.trace_id = {right}.trace_id"
        )
        # Without an alias, the first word must not become the name of the table.
        assert f") AS {left} {sent} spans_public_v1(" in sql
        assert sql.endswith(f") AS {right} ON {left}.trace_id = {right}.trace_id")

    def test_inner_array_join_is_an_array_join(self) -> None:
        sql = _rendered("SELECT k FROM spans AS s INNER ARRAY JOIN mapKeys(s.metadata) AS k")
        assert sql.endswith(") AS s ARRAY JOIN mapKeys(s.metadata) AS k")

    @pytest.mark.parametrize("words", ["INNER SEMI", "ALL CROSS", "LEFT OUTER ANY", "ALL ANY"])
    def test_words_that_do_not_go_together_are_refused(self, words: str) -> None:
        upto_first_word = f"SELECT count() FROM traces AS t {words.split()[0]}"
        with pytest.raises(SqlValidationError) as exc:
            validate(f"SELECT count() FROM traces AS t {words} JOIN spans AS s USING (trace_id)")
        assert str(exc.value).endswith(f"near line 1, column {len(upto_first_word)}")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT count() FROM traces AS all JOIN spans USING (trace_id)",
            "SELECT count() FROM traces `all` JOIN spans USING (trace_id)",
            "WITH all AS (SELECT trace_id FROM traces) "
            "SELECT count() FROM spans JOIN all USING (trace_id)",
        ],
        ids=["after AS", "quoted", "the name of a CTE"],
    )
    def test_all_can_still_be_a_name(self, sql: str) -> None:
        validate(sql)

    @pytest.mark.parametrize("word", ["ALL", "INNER", "LEFT", "FULL OUTER"])
    def test_none_of_them_can_stand_before_union(self, word: str) -> None:
        # sqlglot reads them there, and ClickHouse then answered with a syntax error.
        upto_word = f"SELECT trace_id FROM traces AS t {word.split()[0]}"
        with pytest.raises(SqlValidationError) as exc:
            validate(
                f"SELECT trace_id FROM traces AS t {word} UNION ALL SELECT trace_id FROM spans"
            )
        assert str(exc.value).endswith(f"near line 1, column {len(upto_word)}")
