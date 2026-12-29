"""The SQL dialect the gateway parses and renders with.

sqlglot keeps one slot per clause on a query, so a clause written twice overwrites the
first one without an error. ClickHouse has one legitimate repeat, ``LIMIT n BY columns``
followed by a plain ``LIMIT``: ``LIMIT 2 BY trace_id LIMIT 10`` was checked, rendered and
run as ``LIMIT 10``. ``GatewayClickHouse`` is sqlglot's ClickHouse with three differences:

* ``LIMIT n BY columns`` has a slot of its own, ``limit_by``, rendered before ``LIMIT``.
* Any other clause written twice is a parse error, as it is in ClickHouse.
* The words before ``JOIN`` are read as ClickHouse reads them, so ``INNER ANY JOIN`` parses.

Every gateway stage that parses or renders SQL must use it: sqlglot's own ``"clickhouse"``
does not know the ``limit_by`` slot and would leave the clause out of the query.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import sqlglot.expressions as exp
from sqlglot.dialects.clickhouse import ClickHouse
from sqlglot.tokens import Token, TokenType

_ClauseParser = Callable[[ClickHouse.Parser], tuple[str, exp.Expression | None]]

#: The words that say which of several matches a join keeps. SEMI and ANTI joins always
#: have a side, so INNER goes with the first three only.
_INNER_STRICTNESS = frozenset({TokenType.ALL, TokenType.ANY, TokenType.ASOF})
_STRICTNESS = _INNER_STRICTNESS | {TokenType.SEMI, TokenType.ANTI}


def _parse_limit(parser: ClickHouse.Parser) -> tuple[str, exp.Expression | None]:
    """Parse a ``LIMIT`` into the ``limit_by`` slot if it has a ``BY``, else into ``limit``."""
    limit = parser._parse_limit()
    if not limit.expressions and not limit.args.get("offset"):
        # `LIMIT n OFFSET m BY columns` means `LIMIT m, n BY columns`, so store it as that.
        index = parser._index
        offset = parser._parse_offset()
        if offset and offset.expressions:
            limit.set("offset", offset.expression)
            limit.set("expressions", offset.expressions)
        else:
            parser._retreat(index)
    return ("limit_by" if limit.expressions else "limit"), limit


def _once(parse: _ClauseParser) -> _ClauseParser:
    """Wrap a clause parser so a slot the query has already filled is a parse error."""

    def parse_clause(parser: GatewayClickHouse.Parser) -> tuple[str, exp.Expression | None]:
        start = parser._curr
        key, clause = parse(parser)
        if clause:
            slots = {key}
            if key == "limit" and clause.args.get("offset"):
                slots.add("offset")  # `LIMIT m, n`
            # ClickHouse takes LIMIT BY only before the plain LIMIT and OFFSET.
            conflicts = slots | {"limit", "offset"} if key == "limit_by" else slots
            if conflicts & parser.filled:
                parser.raise_error("Clause is repeated or out of order", start)
            parser.filled |= slots
        return key, clause

    return parse_clause


class GatewayClickHouse(ClickHouse):
    class Parser(ClickHouse.Parser):
        #: The slots already filled on the query being parsed.
        filled: frozenset[str] = frozenset()

        QUERY_MODIFIER_PARSERS: ClassVar[dict[TokenType, _ClauseParser]] = {
            token: _once(parse)
            for token, parse in {
                **ClickHouse.Parser.QUERY_MODIFIER_PARSERS,
                TokenType.LIMIT: _parse_limit,
            }.items()
        }

        def _parse_query_modifiers(self, this: exp.Expression | None) -> exp.Expression | None:
            # A clause can hold a query of its own, so the outer one's slots come back after.
            outer = self.filled
            self.filled = frozenset(k for k, v in this.args.items() if v) if this else frozenset()
            try:
                return super()._parse_query_modifiers(this)
            finally:
                self.filled = outer

        # sqlglot reads the ALL of ``traces ALL JOIN spans`` as the alias of ``traces``.
        JOIN_KINDS = ClickHouse.Parser.JOIN_KINDS | {TokenType.ALL}
        TABLE_ALIAS_TOKENS = ClickHouse.Parser.TABLE_ALIAS_TOKENS - {TokenType.ALL}

        def _parse_join_parts(self) -> tuple[Token | None, Token | None, Token | None]:
            """Read the words before ``JOIN``, also when INNER or OUTER is beside a strictness.

            sqlglot reads one word beside the side, so ``INNER ANY JOIN`` and ``ANY LEFT OUTER
            JOIN`` did not parse. INNER and OUTER change nothing there, so they are dropped.
            """
            method, side, kind = super()._parse_join_parts()
            word = kind.token_type if kind else None
            if side and word in _STRICTNESS:
                self._match(TokenType.OUTER)
            elif word in _INNER_STRICTNESS:
                self._match(TokenType.INNER)
            elif (
                word is TokenType.INNER
                and not side
                and self._match_set(_INNER_STRICTNESS | {TokenType.ARRAY})
            ):
                kind = self._prev
            return method, side, kind

        def parse_set_operation(
            self, this: exp.Expression | None, consume_pipe: bool = False
        ) -> exp.Expression | None:
            # sqlglot takes the same words before UNION, where ClickHouse takes none.
            if not self._match_set(self.SET_OPERATIONS, advance=False):
                return None
            return super().parse_set_operation(this, consume_pipe)

    class Generator(ClickHouse.Generator):
        def offset_limit_modifiers(
            self, expression: exp.Expression, fetch: bool, limit: exp.Fetch | exp.Limit | None
        ) -> list[str]:
            return [
                self.sql(expression, "limit_by"),
                *super().offset_limit_modifiers(expression, fetch, limit),
            ]
