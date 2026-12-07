use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, de};

/// A Gregorian calendar date in canonical YYYY-MM-DD form, with years 0001–9999.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CalendarDate(u32);

pub const DATE_FORMAT: &str = "expected a valid calendar date in YYYY-MM-DD format";

impl CalendarDate {
    pub(crate) const FIRST: Self = Self(10101);
    pub(crate) const LAST: Self = Self(99991231);

    pub(crate) fn from_packed(value: u32) -> Option<Self> {
        let (year, month, day) = (value / 10000, value / 100 % 100, value % 100);
        let days = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
            2 => 28,
            _ => return None,
        };
        (year != 0 && year <= 9999 && day != 0 && day <= days).then_some(Self(value))
    }

    pub(crate) fn packed(self) -> u32 {
        self.0
    }
}

impl FromStr for CalendarDate {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let [y1, y2, y3, y4, b'-', m1, m2, b'-', d1, d2] = *text.as_bytes() else {
            return Err(DATE_FORMAT);
        };
        let mut value = 0;
        for digit in [y1, y2, y3, y4, m1, m2, d1, d2] {
            if !digit.is_ascii_digit() {
                return Err(DATE_FORMAT);
            }
            value = value * 10 + u32::from(digit - b'0');
        }
        Self::from_packed(value).ok_or(DATE_FORMAT)
    }
}

impl fmt::Display for CalendarDate {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            output,
            "{:04}-{:02}-{:02}",
            self.0 / 10000,
            self.0 / 100 % 100,
            self.0 % 100
        )
    }
}

impl<'de> Deserialize<'de> for CalendarDate {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(de::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DateRange {
    lower: Option<CalendarDate>,
    upper: Option<CalendarDate>,
}

impl DateRange {
    pub fn new(
        lower: Option<CalendarDate>,
        upper: Option<CalendarDate>,
    ) -> Result<Self, &'static str> {
        if lower.is_none() && upper.is_none() {
            return Err("provide at least one date bound");
        }
        if let (Some(lower), Some(upper)) = (lower, upper)
            && lower > upper
        {
            return Err("the lower date bound must be on or before the upper bound");
        }
        Ok(Self { lower, upper })
    }

    pub fn lower(self) -> Option<CalendarDate> {
        self.lower
    }

    pub fn upper(self) -> Option<CalendarDate> {
        self.upper
    }

    pub fn start(self) -> CalendarDate {
        self.lower.unwrap_or(CalendarDate::FIRST)
    }

    pub fn end(self) -> CalendarDate {
        self.upper.unwrap_or(CalendarDate::LAST)
    }

    pub fn contains(self, date: CalendarDate) -> bool {
        (self.start()..=self.end()).contains(&date)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_gregorian_dates_and_inclusive_ranges() {
        for value in ["0001-01-01", "2000-02-29", "2024-02-29", "9999-12-31"] {
            assert_eq!(value.parse::<CalendarDate>().unwrap().to_string(), value);
        }
        for value in [
            "0000-01-01",
            "1900-02-29",
            "2025-04-31",
            "2025-4-01",
            "20250401",
        ] {
            assert!(value.parse::<CalendarDate>().is_err(), "{value}");
        }
        let leap = "2024-02-29".parse().unwrap();
        assert!(
            DateRange::new(Some(leap), Some(leap))
                .unwrap()
                .contains(leap)
        );
        assert!(DateRange::new(Some(leap), Some("2024-02-28".parse().unwrap())).is_err());
        assert!(DateRange::new(None, None).is_err());
    }
}
