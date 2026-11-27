"""
SQLite database layer for Smart University Restaurant.
Handles meals history, prediction logging, and demonstration data seeding.
"""
from __future__ import annotations

import random
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "restaurant.db"


def get_connection() -> sqlite3.Connection:
    """Open an active connection with Row factory and foreign keys enabled."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_connection():
    """Context manager that commits on success and rolls back on error."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_tables() -> None:
    """Create the necessary database tables and apply safe schema migrations."""
    with db_connection() as conn:
        # 1. Meals Table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS meals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meal_date TEXT NOT NULL,
                meal_type TEXT NOT NULL,
                quantity_prepared INTEGER NOT NULL CHECK(quantity_prepared >= 0),
                quantity_sold INTEGER NOT NULL DEFAULT 0 CHECK(quantity_sold >= 0),
                food_waste INTEGER NOT NULL DEFAULT 0 CHECK(food_waste >= 0),
                unit_cost REAL NOT NULL DEFAULT 3.0,
                selling_price REAL NOT NULL DEFAULT 0.2,
                weather TEXT NOT NULL DEFAULT 'Sunny',
                is_exam_day INTEGER NOT NULL DEFAULT 0,
                is_holiday INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Migration helper for meals table
        existing_meals_cols = {row["name"] for row in conn.execute("PRAGMA table_info(meals)")}
        migrations = {
            "unit_cost": "REAL NOT NULL DEFAULT 3.0",
            "selling_price": "REAL NOT NULL DEFAULT 0.2",
            "weather": "TEXT NOT NULL DEFAULT 'Sunny'",
            "is_exam_day": "INTEGER NOT NULL DEFAULT 0",
            "is_holiday": "INTEGER NOT NULL DEFAULT 0",
            "notes": "TEXT NOT NULL DEFAULT ''",
            "created_at": "TEXT DEFAULT CURRENT_TIMESTAMP",
        }
        for col, col_def in migrations.items():
            if col not in existing_meals_cols:
                conn.execute(f"ALTER TABLE meals ADD COLUMN {col} {col_def}")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_meals_date ON meals(meal_date)")

        # 2. Predictions Table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                meal_type TEXT NOT NULL,
                predicted_meals INTEGER NOT NULL,
                actual_meals INTEGER DEFAULT NULL,
                error INTEGER DEFAULT NULL,
                model_used TEXT NOT NULL,
                weather TEXT NOT NULL DEFAULT 'Sunny',
                is_exam_day INTEGER NOT NULL DEFAULT 0,
                is_holiday INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(prediction_date)")


# ---------------------------------------------------------------------------
# Meals CRUD Operations
# ---------------------------------------------------------------------------

def add_meal(data: dict[str, Any]) -> int:
    """Insert a new meal record with all operational and contextual features."""
    prepared = int(data["quantity_prepared"])
    sold = int(data["quantity_sold"])

    if prepared <= 0:
        raise ValueError("La quantité préparée doit être supérieure à zéro.")

    if sold < 0 or sold > prepared:
        raise ValueError("La quantité servie/vendue doit être comprise entre 0 et la quantité préparée.")

    waste = prepared - sold
    unit_cost = float(data.get("unit_cost", 3.0))
    selling_price = float(data.get("selling_price", 0.2))
    weather = str(data.get("weather", "Sunny"))
    is_exam_day = int(bool(data.get("is_exam_day", 0)))
    is_holiday = int(bool(data.get("is_holiday", 0)))
    notes = str(data.get("notes", "")).strip()

    with db_connection() as conn:
        cur = conn.execute("""
            INSERT INTO meals (
                meal_date, meal_type, quantity_prepared, quantity_sold,
                food_waste, unit_cost, selling_price, weather,
                is_exam_day, is_holiday, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(data["meal_date"]),
            str(data["meal_type"]),
            prepared,
            sold,
            waste,
            unit_cost,
            selling_price,
            weather,
            is_exam_day,
            is_holiday,
            notes
        ))
        return int(cur.lastrowid)


def update_meal(meal_id: int, data: dict[str, Any]) -> None:
    """Update an existing meal record without discarding contextual attributes."""
    prepared = int(data["quantity_prepared"])
    sold = int(data["quantity_sold"])

    if prepared <= 0:
        raise ValueError("La quantité préparée doit être supérieure à zéro.")

    if sold < 0 or sold > prepared:
        raise ValueError("La quantité servie doit être comprise entre 0 et la quantité préparée.")

    waste = prepared - sold
    unit_cost = float(data.get("unit_cost", 3.0))
    selling_price = float(data.get("selling_price", 0.2))
    weather = str(data.get("weather", "Sunny"))
    is_exam_day = int(bool(data.get("is_exam_day", 0)))
    is_holiday = int(bool(data.get("is_holiday", 0)))
    notes = str(data.get("notes", "")).strip()

    with db_connection() as conn:
        conn.execute("""
            UPDATE meals SET
                meal_date = ?,
                meal_type = ?,
                quantity_prepared = ?,
                quantity_sold = ?,
                food_waste = ?,
                unit_cost = ?,
                selling_price = ?,
                weather = ?,
                is_exam_day = ?,
                is_holiday = ?,
                notes = ?
            WHERE id = ?
        """, (
            str(data["meal_date"]),
            str(data["meal_type"]),
            prepared,
            sold,
            waste,
            unit_cost,
            selling_price,
            weather,
            is_exam_day,
            is_holiday,
            notes,
            int(meal_id)
        ))


def delete_meal(meal_id: int) -> None:
    """Delete a meal record by ID."""
    with db_connection() as conn:
        conn.execute("DELETE FROM meals WHERE id = ?", (int(meal_id),))


def get_meals(start_date: str | None = None, end_date: str | None = None) -> list[dict[str, Any]]:
    """Fetch meal records, optionally filtered by date range, ordered by date descending."""
    query = "SELECT * FROM meals"
    params: list[Any] = []
    conditions: list[str] = []

    if start_date:
        conditions.append("meal_date >= ?")
        params.append(start_date)
    if end_date:
        conditions.append("meal_date <= ?")
        params.append(end_date)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY meal_date DESC, id DESC"

    with db_connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def get_meal_by_id(meal_id: int) -> dict[str, Any] | None:
    """Fetch a single meal by primary key ID."""
    with db_connection() as conn:
        row = conn.execute("SELECT * FROM meals WHERE id = ?", (int(meal_id),)).fetchone()
        return dict(row) if row else None


def get_meal_count() -> int:
    """Return total number of saved meal records."""
    with db_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM meals").fetchone()[0])


def clear_all_meals() -> None:
    """Clear all meals from the table."""
    with db_connection() as conn:
        conn.execute("DELETE FROM meals")


# ---------------------------------------------------------------------------
# Predictions Operations
# ---------------------------------------------------------------------------

def add_prediction(data: dict[str, Any]) -> int:
    """Store an ML-generated prediction for future tracking."""
    with db_connection() as conn:
        cur = conn.execute("""
            INSERT INTO predictions (
                prediction_date, meal_type, predicted_meals, actual_meals,
                error, model_used, weather, is_exam_day, is_holiday, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(data["prediction_date"]),
            str(data["meal_type"]),
            int(data["predicted_meals"]),
            data.get("actual_meals"),
            data.get("error"),
            str(data["model_used"]),
            str(data.get("weather", "Sunny")),
            int(bool(data.get("is_exam_day", 0))),
            int(bool(data.get("is_holiday", 0))),
            str(data.get("notes", "")).strip()
        ))
        return int(cur.lastrowid)


def get_predictions(limit: int | None = None) -> list[dict[str, Any]]:
    """Fetch past predictions ordered by prediction date descending."""
    query = "SELECT * FROM predictions ORDER BY prediction_date DESC, id DESC"
    params: list[Any] = []
    if limit:
        query += " LIMIT ?"
        params.append(int(limit))
    with db_connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def update_prediction_actual(pred_id: int, actual_meals: int) -> None:
    """Update a prediction with the real meal count observed and compute error."""
    with db_connection() as conn:
        row = conn.execute("SELECT predicted_meals FROM predictions WHERE id = ?", (int(pred_id),)).fetchone()
        if not row:
            return
        predicted = row["predicted_meals"]
        error = int(actual_meals) - int(predicted)
        conn.execute("""
            UPDATE predictions
            SET actual_meals = ?, error = ?
            WHERE id = ?
        """, (int(actual_meals), error, int(pred_id)))


def delete_prediction(pred_id: int) -> None:
    """Delete a prediction record by ID."""
    with db_connection() as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(pred_id),))


# ---------------------------------------------------------------------------
# Demonstration Data Seeder (Academic Realism)
# ---------------------------------------------------------------------------

def seed_demo_data(n_days: int = 90) -> int:
    """
    Populates the database with realistic historical academic restaurant data.
    Designed for university demonstrations:
      - Weekdays (Mon-Thu): Regular demand ~400-470 meals.
      - Fridays: Lower demand ~280-340 meals (students traveling home).
      - Weekends (Sat-Sun): Closed or minimal (0-40 meals).
      - Exam Periods: High demand ~480-530 meals.
      - Holidays: Closed (0 meals).
      - Weather impact: Rainy/Cold slightly decreases turnout.
      - Preparation buffer: Kitchen cooks 5-15% more, generating realistic waste.
    """
    start_date = date.today() - timedelta(days=n_days + 1)
    weather_options = ["Sunny", "Sunny", "Cloudy", "Rainy", "Cold"]
    count_added = 0

    # Ensure tables exist
    create_tables()

    # Academic exam period simulation (e.g. days 40 to 52)
    exam_start = start_date + timedelta(days=35)
    exam_end = start_date + timedelta(days=47)

    # University holiday simulation (e.g. days 65 to 72)
    holiday_start = start_date + timedelta(days=65)
    holiday_end = start_date + timedelta(days=72)

    with db_connection() as conn:
        for i in range(1, n_days + 1):
            curr_date = start_date + timedelta(days=i)
            weekday = curr_date.weekday()  # 0=Monday, 4=Friday, 5=Saturday, 6=Sunday

            is_holiday = int(holiday_start <= curr_date <= holiday_end)
            is_exam = int(exam_start <= curr_date <= exam_end and not is_holiday)
            weather = random.choice(weather_options)

            if is_holiday:
                prepared = 0
                sold = 0
                waste = 0
            elif weekday in (5, 6):
                # Weekend: closed or very small brunch/snack
                prepared = random.choice([0, 0, 30, 40])
                sold = min(prepared, random.randint(prepared - 5, prepared)) if prepared > 0 else 0
                waste = prepared - sold
            else:
                # Base weekday demand for Lunch
                if weekday == 4:
                    # Friday drop
                    base_demand = random.randint(290, 340)
                else:
                    # Monday-Thursday standard
                    base_demand = random.randint(390, 460)

                if is_exam:
                    base_demand += random.randint(60, 90)

                if weather == "Rainy":
                    base_demand -= random.randint(25, 45)
                elif weather == "Cold":
                    base_demand -= random.randint(15, 30)

                sold = max(50, base_demand)
                # Kitchen prepares slightly more (5% to 15% safety margin)
                margin = random.uniform(1.05, 1.15)
                prepared = int(round(sold * margin))
                waste = prepared - sold

            conn.execute("""
                INSERT INTO meals (
                    meal_date, meal_type, quantity_prepared, quantity_sold,
                    food_waste, unit_cost, selling_price, weather,
                    is_exam_day, is_holiday, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                curr_date.isoformat(),
                "Lunch",
                prepared,
                sold,
                waste,
                3.0,   # 3.000 TND unit preparation cost
                0.2,   # 0.200 TND student subsidized meal ticket
                weather,
                is_exam,
                is_holiday,
                "Donnée simulée" if is_holiday or is_exam else ""
            ))
            count_added += 1

    return count_added
