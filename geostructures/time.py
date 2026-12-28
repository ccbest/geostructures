"""Data structures for time intervals and milestones"""

from __future__ import annotations

__all__ = ['TimeInterval', 'GEOTIME_TYPE']

from datetime import datetime, timedelta, timezone, tzinfo
from typing import List, Optional, Sequence, Tuple, Union, cast

import numpy as np
from pydantic import TypeAdapter
from geostructures.utils.conditional_imports import import_optional


_DEFAULT_DATE_FORMATS = [
    '%Y-%m-%dT%H:%M:%S.%f%z',
    '%Y-%m-%dT%H:%M:%S.%f',
    '%Y-%m-%dT%H:%M:%S%z',
    '%Y-%m-%dT%H:%M:%S',
    '%Y-%m-%d %H:%M:%S.%f%z',
    '%Y-%m-%d %H:%M:%S.%f',
    '%Y-%m-%d %H:%M:%S%z',
    '%Y-%m-%d %H:%M:%S',
    '%Y-%m-%d',
]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_UTC = timezone.utc
# Converting to a timezone shifts by less than a day, so only instants within a
# day of datetime's limits can fail to convert back
_SAFE_MIN = (datetime.min.replace(tzinfo=_UTC) - _EPOCH) // timedelta(microseconds=1) + 86_400_000_000
_SAFE_MAX = (datetime.max.replace(tzinfo=_UTC) - _EPOCH) // timedelta(microseconds=1) - 86_400_000_000

# Lax coercion for values that aren't already datetimes/timedeltas (e.g. ISO
# strings), matching what the constructor accepted when validated by pydantic
_START_ADAPTER = TypeAdapter(datetime)
_END_ADAPTER = TypeAdapter(Union[datetime, timedelta])  # type: ignore


def _as_aware(dt: datetime) -> datetime:
    """Treat a naive datetime as UTC"""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=_UTC)


def _to_micros(dt: datetime) -> int:
    """
    Microseconds since the Unix epoch, for a timezone-aware datetime or
    pandas Timestamp. Digits below a microsecond are dropped (floored).
    """
    if type(dt) is not datetime:  # pylint: disable=unidiomatic-typecheck
        asm8 = getattr(dt, 'asm8', None)
        if asm8 is not None:
            # pandas Timestamp, as a numpy datetime64 (UTC) in its own unit;
            # converting the unit floors, and avoids .value, which overflows
            # outside the nanosecond range
            if dt != dt:  # pylint: disable=comparison-with-itself
                raise ValueError('TimeInterval endpoints may not be NaT')
            return int(asm8.astype('datetime64[us]').astype('int64'))

    delta = dt - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _to_datetime(micros: int, tz: tzinfo) -> datetime:
    """Inverse of _to_micros, in the given timezone"""
    return (_EPOCH + timedelta(microseconds=micros)).astimezone(tz)


def _representable(micros: int, tz: tzinfo) -> bool:
    """Whether an instant can be expressed as a datetime in the given timezone"""
    if _SAFE_MIN < micros < _SAFE_MAX:
        return True
    try:
        _to_datetime(micros, tz)
    except OverflowError:
        return False
    return True


def _endpoint(dt: datetime) -> Tuple[int, tzinfo]:
    """The (microseconds, timezone) a datetime is stored as; naive datetimes are treated as UTC"""
    dt = _as_aware(dt)
    tz = cast(tzinfo, dt.tzinfo)
    micros = _to_micros(dt)
    # Any datetime in UTC can be converted back, so only other timezones need checking
    if tz is not _UTC and not _representable(micros, tz):
        raise ValueError(f'{dt} lies outside the range of datetimes representable in UTC')
    return micros, tz


class TimeInterval:
    """
    A class representing a right-open time interval.

    Each endpoint is stored as an integer count of microseconds since the
    Unix epoch (UTC), alongside the timezone it was provided in. The start and
    end properties return datetimes in that original timezone; naive
    datetimes are treated as UTC. Each is rebuilt on first access and cached.
    """

    __slots__ = ('_start', '_end', '_start_tz', '_end_tz', '_start_dt', '_end_dt')

    _start: int
    _end: int
    _start_tz: tzinfo
    _end_tz: tzinfo
    _start_dt: Optional[datetime]
    _end_dt: Optional[datetime]

    def __init__(
        self,
        start: datetime = datetime.min,
        end: Union[datetime, timedelta] = datetime.max,
    ):
        """Check to make sure end is after start"""
        if not isinstance(start, datetime):
            start = _START_ADAPTER.validate_python(start)
        if not isinstance(end, (datetime, timedelta)):
            end = _END_ADAPTER.validate_python(end)

        start_micros, start_tz = _endpoint(start)
        if isinstance(end, timedelta):
            # Added to the instant, so the interval lasts exactly that long even
            # across a daylight saving change
            end_micros, end_tz = start_micros + end // timedelta(microseconds=1), start_tz
            if not _representable(end_micros, end_tz):
                raise ValueError(f'{start} + {end} lies outside the range of representable datetimes')
        else:
            end_micros, end_tz = _endpoint(end)

        if end_micros < start_micros:
            raise ValueError(
                f'end date {_to_datetime(end_micros, end_tz)} must not be less than '
                f'start date {_to_datetime(start_micros, start_tz)}'
            )

        self._start, self._start_tz = start_micros, start_tz
        self._end, self._end_tz = end_micros, end_tz
        self._start_dt = self._end_dt = None

    @classmethod
    def _from_micros(
        cls,
        start: int,
        end: int,
        start_tz: tzinfo = _UTC,
        end_tz: tzinfo = _UTC,
    ) -> TimeInterval:
        """
        Create an interval directly from its stored representation, skipping
        validation. Callers are responsible for end >= start and both
        endpoints being representable as datetimes.
        """
        new = cls.__new__(cls)
        new._start, new._end = start, end
        new._start_tz, new._end_tz = start_tz, end_tz
        new._start_dt = new._end_dt = None
        return new

    @property
    def start(self) -> datetime:
        """The (inclusive) start of the interval, in the timezone it was provided in"""
        dt = self._start_dt
        if dt is None:
            dt = self._start_dt = _to_datetime(self._start, self._start_tz)
        return dt

    @property
    def end(self) -> datetime:
        """The (exclusive) end of the interval, in the timezone it was provided in"""
        dt = self._end_dt
        if dt is None:
            dt = self._end_dt = _to_datetime(self._end, self._end_tz)
        return dt

    def __getstate__(self):
        return self._start, self._end, self._start_tz, self._end_tz

    def __setstate__(self, state):
        self._start_dt = self._end_dt = None
        if isinstance(state, dict):
            # Pickled before intervals stored microseconds: {'start': ..., 'end': ...}
            (self._start, self._start_tz), (self._end, self._end_tz) = (
                _endpoint(state['start']), _endpoint(state['end'])
            )
            return
        self._start, self._end, self._start_tz, self._end_tz = state

    def __eq__(self, other) -> bool:
        """Test equality"""
        if not isinstance(other, TimeInterval):
            return False

        return self._start == other._start and self._end == other._end

    def __repr__(self):
        """REPL representation"""
        return f'<TimeInterval [{self.start.isoformat()} - {self.end.isoformat()})>'

    def __contains__(self, time: Union[datetime, TimeInterval]) -> bool:
        """Returns true if datetime is within range"""
        if isinstance(time, datetime):
            if time != time:  # pylint: disable=comparison-with-itself
                # pandas NaT, which isn't in any interval
                return False
            micros = _to_micros(_as_aware(time))
            if self.is_instant:
                return self._start == micros
            return self._start <= micros < self._end

        if isinstance(time, TimeInterval):
            return self.issuperset(time)

        raise ValueError('TimeIntervals may only contain datetimes and other TimeIntervals.')

    def __hash__(self) -> int:
        return hash((self._start, self._end))

    @property
    def elapsed(self) -> timedelta:
        """Returns elapsed time (as a timedelta) for the interval"""
        return timedelta(microseconds=self._end - self._start)

    @property
    def is_instant(self) -> bool:
        return self._start == self._end

    @staticmethod
    def _from_fastkml(fastkml_time):
        """
        Create a TimeInterval from the FastKML equivalent, or None if the
        FastKML object carries no time information.

        KML allows open-ended TimeSpans (only a <begin> or only an <end>);
        TimeIntervals are always bounded, so these become zero-length
        intervals at the known endpoint.
        """
        import_optional('fastkml')
        from fastkml.times import TimeSpan, TimeStamp

        if isinstance(fastkml_time, TimeStamp):
            if fastkml_time.timestamp is None:
                return None
            return TimeInterval(fastkml_time.timestamp.dt, fastkml_time.timestamp.dt)

        if isinstance(fastkml_time, TimeSpan):
            begin = fastkml_time.begin.dt if fastkml_time.begin is not None else None
            end = fastkml_time.end.dt if fastkml_time.end is not None else None
            if begin is None and end is None:
                return None
            if begin is None:
                begin = end
            if end is None:
                end = begin
            return TimeInterval(begin, end)

        raise ValueError('Unrecognized FastKML time object.')

    @staticmethod
    def _parse_timestamp(
        time_str: str,
        formats: Optional[List[str]] = None
    ) -> datetime:
        formats = formats or _DEFAULT_DATE_FORMATS
        for fmt in formats:
            try:
                return datetime.strptime(time_str, fmt)
            except ValueError:
                continue
        raise ValueError(f'Date format was not recognized; {time_str}')

    def _to_fastkml(self):
        """Convert to a FastKML equivalent object."""
        import_optional('fastkml')
        from fastkml.times import TimeSpan, TimeStamp, KmlDateTime

        if self.is_instant:
            return TimeStamp(timestamp=KmlDateTime(dt=self.start))

        return TimeSpan(begin=KmlDateTime(self.start), end=KmlDateTime(self.end))

    def copy(self):
        return self._from_micros(self._start, self._end, self._start_tz, self._end_tz)

    @classmethod
    def from_str(
        cls,
        start: str,
        end: Optional[str] = None,
        time_format: Optional[Union[str, List[str]]] = None
    ) -> GEOTIME_TYPE:
        """
        Create a TimeInterval from stringified timestamp(s). A limited number
        of default common timestamp formats will be checked; you may pass one or
        more custom formats to use instead.

        Uses standard python strptime format codes, documented here:
        https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes

        Args:
            start: (str)
                The start time, as a string

            end: (str) (Optional)
                The end time, as a string. If no end time is provided, the start time be also
                be treated as the end time.

            time_format: (Union[str, List[str]]) (Optional)
                Any custom timestamp formats to attempt parsing with.

        Returns:
            TimeInterval
        """
        if isinstance(time_format, str):
            time_format = [time_format]

        parsed_start = cls._parse_timestamp(start, time_format)
        if end is None:
            return cls(parsed_start, parsed_start)

        parsed_end = cls._parse_timestamp(end, time_format)
        return cls(parsed_start, parsed_end)

    def intersects(self, other: Union[datetime, TimeInterval]) -> bool:
        """Test whether this time interval intersects with another interval or point in time"""
        if isinstance(other, datetime):
            return other in self
        return not other.isdisjoint(self)

    def intersection(self, other: TimeInterval) -> Optional[TimeInterval]:
        """Returns a TimeInterval common to both time intervals. Will return None if impossible"""
        if self.isdisjoint(other):
            return None
        # Ties keep self's endpoint (and so its timezone), as max()/min() would
        start = other if other._start > self._start else self
        end = other if other._end < self._end else self
        return self._from_micros(start._start, end._end, start._start_tz, end._end_tz)

    def isdisjoint(self, other: TimeInterval) -> bool:
        """
        Returns True if time intervals do not overlap.

        Intervals are right-open, so an instant sitting exactly on another
        interval's (exclusive) end bound is disjoint from it. Two instants
        are disjoint unless they are equal.
        """
        if self.is_instant and other.is_instant:
            return self._start != other._start
        if self.is_instant:
            return not other._start <= self._start < other._end
        if other.is_instant:
            return not self._start <= other._start < self._end
        return self._end <= other._start or self._start >= other._end

    def issubset(self, other: TimeInterval) -> bool:
        """Returns True if time interval is contained entirely within other interval"""
        return (other._start <= self._start) and (self._end <= other._end)

    def issuperset(self, other: TimeInterval) -> bool:
        """Returns True if other interval is contained entirely within time interval"""
        return other.issubset(self)

    def union(self, other: TimeInterval) -> TimeInterval:
        """Returns a TimeInterval that spans both time intervals"""
        start = other if other._start < self._start else self
        end = other if other._end > self._end else self
        return self._from_micros(start._start, end._end, start._start_tz, end._end_tz)


GEOTIME_TYPE = Union[datetime, TimeInterval]


def _zone_key(zone: Optional[tzinfo]) -> object:
    """
    What two zones share where they are the same zone: the name of one that has
    one (pytz gives a zone's rows an object for each offset it has had), the
    offset of a fixed one, else the object itself
    """
    name = getattr(zone, 'key', None) or getattr(zone, 'zone', None)
    if name is not None or zone is None:
        return name
    offset = zone.utcoffset(None)
    return id(zone) if offset is None else offset


class _Zones:
    """
    One endpoint's timezone for each row of a time store: held once when every
    row shares it, otherwise as a small integer code per row into a tuple of
    the distinct zones. Zones are told apart by identity, so a row gives back
    the very object it was stored with.
    """

    __slots__ = ('zone', 'codes', 'zones')

    def __init__(
        self,
        zone: Optional[tzinfo] = None,
        codes: Optional[np.ndarray] = None,
        zones: Tuple[Optional[tzinfo], ...] = (),
    ):
        self.zone, self.codes, self.zones = zone, codes, zones

    @classmethod
    def from_rows(cls, tzs: np.ndarray) -> _Zones:
        """Compact an object array holding each row's timezone (None where a row has none)"""
        objects = tzs.tolist()
        distinct = list({id(x): x for x in objects}.values())
        if len(distinct) <= 1:
            return cls(distinct[0] if distinct else None)

        index = {id(x): i for i, x in enumerate(distinct)}
        dtype = np.uint8 if len(distinct) <= 256 else np.uint32
        codes = np.fromiter((index[id(x)] for x in objects), dtype=dtype, count=len(objects))
        return cls(codes=codes, zones=tuple(distinct))

    @property
    def shared(self) -> bool:
        """Whether every row has the same zone"""
        return self.codes is None

    def at(self, row: int) -> Optional[tzinfo]:
        """The zone of a row"""
        if self.codes is None:
            return self.zone
        return self.zones[int(self.codes[row])]

    def pick(self, use_self: np.ndarray, other: _Zones) -> _Zones:
        """Each row's zone from self where use_self is True, otherwise from other"""
        if self.codes is None and other.codes is None and self.zone is other.zone:
            return self
        # By identity, as from_rows tells them apart: equal zones (timezone.utc
        # and timezone(timedelta(0)), say) stay separate objects
        zones = tuple({id(x): x for x in (
            (self.zones if self.codes is not None else (self.zone,))
            + (other.zones if other.codes is not None else (other.zone,))
        )}.values())
        index = {id(x): i for i, x in enumerate(zones)}

        def _codes(z: _Zones) -> np.ndarray:
            if z.codes is None:
                return np.full(len(use_self), index[id(z.zone)], dtype=np.uint32)
            remap = np.array([index[id(x)] for x in z.zones], dtype=np.uint32)
            return remap[z.codes]

        codes = np.where(use_self, _codes(self), _codes(other))
        return _Zones(codes=codes.astype(np.uint8 if len(zones) <= 256 else np.uint32), zones=zones)

    def concat(self, other: _Zones, n: int, k: int, timed: Tuple[bool, bool]) -> _Zones:
        """
        The zones of self's n rows followed by other's k. timed says whether
        any row of each has a time: the zone of a row without one is never
        read, so a side with no time takes the other's zone
        """
        if not timed[1] and self.codes is None:
            return self
        if not timed[0] and other.codes is None:
            return other
        if self.codes is None and other.codes is None and self.zone is other.zone:
            return self
        both = np.concatenate([np.ones(n, dtype=bool), np.zeros(k, dtype=bool)])
        return _Zones.pick(self._padded(0, k), both, other._padded(n, 0))

    def _padded(self, before: int, after: int) -> _Zones:
        """These zones with rows added before and after them (their zone is never read)"""
        if self.codes is None:
            return self
        codes = np.concatenate([
            np.zeros(before, dtype=self.codes.dtype), self.codes,
            np.zeros(after, dtype=self.codes.dtype),
        ])
        return _Zones(codes=codes, zones=self.zones)

    def take(self, idx: Union[np.ndarray, slice]) -> _Zones:
        if self.codes is None:
            return self
        return _Zones(codes=self.codes[idx], zones=self.zones)


def _zones(tz: Union[np.ndarray, tzinfo, None]) -> _Zones:
    """An endpoint's zones from a per-row object array, or one zone for every row"""
    if isinstance(tz, np.ndarray):
        return _Zones.from_rows(tz)
    return _Zones(tz)


def _all(mask: np.ndarray) -> bool:
    return bool(mask.all()) if len(mask) else True


class _TimeColumns:
    """
    Row-aligned time for a sequence of shapes: start and end microseconds,
    whether each row has a time at all, and each endpoint's timezone.

    Held as small as the rows allow: the end is the very same array as the
    start when every row's start and end are equal sources (e.g. one time
    column), "has a time" is a mask only when some row has none, and each
    endpoint's timezone is held once when every row shares it (see _Zones).
    Rows without a time hold 0 in starts and ends.
    """

    __slots__ = ('starts', 'ends', '_has', '_start_zones', '_end_zones')

    def __init__(
        self,
        starts: np.ndarray,
        ends: np.ndarray,
        has: Optional[np.ndarray],
        start_zones: _Zones,
        end_zones: _Zones,
    ):
        self.starts, self.ends, self._has = starts, ends, has
        self._start_zones, self._end_zones = start_zones, end_zones

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def has_dt(self) -> np.ndarray:
        """Whether each row has a time"""
        if self._has is None:
            return np.ones(len(self.starts), dtype=bool)
        return self._has

    @classmethod
    def from_intervals(cls, dts: Sequence[Optional[TimeInterval]]) -> _TimeColumns:
        """Gather the columns from intervals (None for rows without time)"""
        n = len(dts)
        starts, ends = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        start_tz, end_tz = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
        idx = [i for i, dt in enumerate(dts) if dt is not None]
        timed = [dts[i] for i in idx]
        starts[idx] = [dt._start for dt in timed]  # type: ignore[union-attr]
        ends[idx] = [dt._end for dt in timed]  # type: ignore[union-attr]
        start_tz[idx] = [dt._start_tz for dt in timed]  # type: ignore[union-attr]
        end_tz[idx] = [dt._end_tz for dt in timed]  # type: ignore[union-attr]
        has_dt = np.zeros(n, dtype=bool)
        has_dt[idx] = True
        return cls(
            starts, ends, None if _all(has_dt) else has_dt, _zones(start_tz), _zones(end_tz)
        )

    @classmethod
    def from_endpoints(
        cls,
        starts: np.ndarray,
        has_start: Optional[np.ndarray],
        start_tz: Union[np.ndarray, tzinfo, None],
        ends: np.ndarray,
        has_end: Optional[np.ndarray],
        end_tz: Union[np.ndarray, tzinfo, None],
    ) -> _TimeColumns:
        """
        Combine separately-recorded start and end times, either of which may
        be missing. A row with only one endpoint becomes an instant at it.
        Raises ValueError where an end precedes its start, as TimeInterval does.

        Each presence mask may be None, meaning every row has that endpoint,
        and each timezone may be an object array holding a zone per row, or
        one zone for every row. Arrays are kept as given where no row needs
        filling from the other endpoint, so a view of a source column stays a
        view; passing the same array (and mask) for both endpoints keeps one.
        """
        # An endpoint no row has is the other endpoint, as from_endpoints
        # fills it row by row; sharing it keeps one array
        if has_end is not None and len(has_end) and not has_end.any():
            ends, has_end, end_tz = starts, has_start, start_tz
        elif has_start is not None and len(has_start) and not has_start.any():
            starts, has_start, start_tz = ends, has_end, end_tz

        all_start = has_start is None or _all(has_start)
        all_end = has_end is None or _all(has_end)
        start_zones, end_zones = _zones(start_tz), _zones(end_tz)
        same = ends is starts and (has_end is has_start or (all_start and all_end))

        start_mask = np.ones(len(starts), dtype=bool) if has_start is None else has_start
        end_mask = np.ones(len(ends), dtype=bool) if has_end is None else has_end
        if not same:
            late = ends < starts
            if not all_start:
                late &= start_mask
            if not all_end:
                late &= end_mask
            if late.any():
                row = int(np.flatnonzero(late)[0])
                raise ValueError(
                    f'end date {_to_datetime(int(ends[row]), end_zones.at(row) or _UTC)} must not '
                    f'be less than start date {_to_datetime(int(starts[row]), start_zones.at(row) or _UTC)}'
                )

        if all_start and all_end:
            return cls(starts, starts if same else ends, None, start_zones, end_zones)

        new_starts = starts if all_start else np.where(start_mask, starts, ends)
        new_ends = new_starts if same else (ends if all_end else np.where(end_mask, ends, starts))
        has = start_mask | end_mask
        return cls(
            new_starts,
            new_ends,
            None if _all(has) else has,
            start_zones if all_start else start_zones.pick(start_mask, end_zones),
            end_zones if all_end else end_zones.pick(end_mask, start_zones),
        )

    @classmethod
    def untimed(cls, n: int) -> _TimeColumns:
        """n rows, none with a time"""
        zeros = np.zeros(n, dtype=np.int64)
        return cls(zeros, zeros, np.zeros(n, dtype=bool), _Zones(), _Zones())

    def concat(self, other: _TimeColumns) -> _TimeColumns:
        """These rows followed by other's"""
        n, k = len(self), len(other)
        timed = (
            n > 0 and (self._has is None or bool(self._has.any())),
            k > 0 and (other._has is None or bool(other._has.any())),
        )
        starts = np.concatenate([self.starts, other.starts])
        one = self.ends is self.starts and other.ends is other.starts
        ends = starts if one else np.concatenate([self.ends, other.ends])
        has = None
        if self._has is not None or other._has is not None:
            has = np.concatenate([self.has_dt, other.has_dt])
            if _all(has):
                has = None
        return _TimeColumns(
            starts, ends, has,
            self._start_zones.concat(other._start_zones, n, k, timed),
            self._end_zones.concat(other._end_zones, n, k, timed),
        )

    def zone(self, end: bool) -> Optional[tzinfo]:
        """
        The zone every row with a time has for its start (or end), told apart
        by what they are and not as objects (see _zone_key); None where they
        have several, or no row has a time
        """
        zones = self._end_zones if end else self._start_zones
        if zones.codes is None:
            return zones.zone
        codes = zones.codes if self._has is None else zones.codes[self._has]
        used = [zones.zones[i] for i in np.flatnonzero(np.bincount(codes)).tolist()]
        return used[0] if len({_zone_key(x) for x in used}) == 1 else None

    def take(self, idx: Union[np.ndarray, slice]) -> _TimeColumns:
        starts = self.starts[idx]
        return _TimeColumns(
            starts,
            starts if self.ends is self.starts else self.ends[idx],
            None if self._has is None else self._has[idx],
            self._start_zones.take(idx),
            self._end_zones.take(idx),
        )

    def holds(self, row: int, dt: Optional[TimeInterval]) -> bool:
        """Whether dt is the time of a row, zones and all"""
        # pylint: disable=protected-access
        if dt is None or (self._has is not None and not self._has[row]):
            return dt is None and self._has is not None and not self._has[row]
        return (
            dt._start == self.starts[row] and dt._end == self.ends[row]
            and dt._start_tz is self._start_zones.at(row) and dt._end_tz is self._end_zones.at(row)
        )

    def interval(self, row: int) -> Optional[TimeInterval]:
        """The TimeInterval for a row, or None if it has no time"""
        if self._has is not None and not self._has[row]:
            return None
        return TimeInterval._from_micros(  # pylint: disable=protected-access
            int(self.starts[row]), int(self.ends[row]),
            self._start_zones.at(row), self._end_zones.at(row),  # type: ignore[arg-type]
        )
