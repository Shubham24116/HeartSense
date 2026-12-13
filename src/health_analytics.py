"""Screening calculations for the educational health analytics page."""

import math


def calculate_bmi(weight_kg, height_cm):
    """Return BMI from kilograms and centimeters after validating the inputs."""
    if not math.isfinite(weight_kg) or not math.isfinite(height_cm):
        raise ValueError("Weight and height must be finite numbers.")
    if not 20 <= weight_kg <= 500:
        raise ValueError("Enter a weight between 20 and 500 kg.")
    if not 100 <= height_cm <= 250:
        raise ValueError("Enter a height between 100 and 250 cm.")
    height_m = height_cm / 100
    return weight_kg / (height_m * height_m)


def bmi_category(bmi):
    """Return the standard CDC category for adults aged 20 and older."""
    if not math.isfinite(bmi) or bmi <= 0:
        raise ValueError("BMI must be a positive finite number.")
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Healthy weight"
    if bmi < 30:
        return "Overweight"
    return "Obesity"


def blood_pressure_category(systolic, diastolic):
    """Return the AHA blood pressure band; elevated value takes precedence."""
    if not (50 <= systolic <= 300 and 30 <= diastolic <= 200):
        raise ValueError("Enter a plausible systolic and diastolic reading.")
    if systolic > 180 or diastolic > 120:
        return "Very high (hypertensive crisis range)"
    if systolic >= 140 or diastolic >= 90:
        return "High blood pressure, stage 2 range"
    if systolic >= 130 or diastolic >= 80:
        return "High blood pressure, stage 1 range"
    if systolic >= 120 and diastolic < 80:
        return "Elevated range"
    return "Normal range"


def total_cholesterol_category(total_mg_dl):
    """Return conventional total cholesterol reference categories for adults."""
    if not 50 <= total_mg_dl <= 1000:
        raise ValueError("Enter a total cholesterol reading between 50 and 1000 mg/dL.")
    if total_mg_dl < 200:
        return "Desirable range"
    if total_mg_dl < 240:
        return "Borderline high range"
    return "High range"


def resting_heart_rate_category(beats_per_minute):
    """Compare a resting adult heart rate with the usual 60–100 bpm range."""
    if not 20 <= beats_per_minute <= 250:
        raise ValueError("Enter a resting heart rate between 20 and 250 bpm.")
    if beats_per_minute < 60:
        return "Below the typical adult range"
    if beats_per_minute <= 100:
        return "Within the typical adult range"
    return "Above the typical adult range"
