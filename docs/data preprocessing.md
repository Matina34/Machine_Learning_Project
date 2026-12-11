# Data Preprocessing

We Load the dataset using Pandas.

the target variable is ‘is_canceled’

Rename adr to price_per_night for clarity.

## 2. Missing Value Handling

| Column | Transformation | Reason |
|---|---|---|
| company | We created has_company (0/1), then drop the original column. | 94.3% missing values so it doesn’t add much. |
| agent | Replace missing values with 0 | No agent data so 0 is best choice. |
| country | Replace missing values with Unknown. | Preserve observations. |
| children | Replace missing values with 0 | Assume missing values indicate no children recorded. |

## 3. Data Cleaning

### Price validation

- We remove rows where price_per_night is negative or exceeds €1,000 ( only 1 entry each, they are probably entry errors)

### Data leakage removal

We drop the following columns:

- reservation_status: directly reveals the booking outcome.
- reservation_status_date: records information about the final reservation status.
- assigned_room_type: potentially unavailable at prediction time.

## 4. Feature Engineering

We create the following features:

| Feature | Transformation |
|---|---|
| total_nights | Weekend nights + weekday nights. |
| total_guests | Adults + children + babies. |
| weekend_share | Weekend nights / total nights. |
| has_kids | 1 if children or babies are present. |
| has_parking | 1 if parking spaces are required. |
| has_prev_cancellation | 1 if previous cancellations > 0. |
| has_booking_changes | 1 if booking changes > 0. |
| zero_night_stay | 1 if total nights = 0. |

For weekend_share, the denominator is replaced with 1 when total nights are zero to avoid division by zero.

## 5. Categorical Feature Grouping

### Country:

- Group countries representing less than 1% of observations into ‘Other’ .

### Arrival date:

- Create arrival_week_of_month from arrival_date_day_of_month.

Divide the month into four periods: days 1–7, 8–14, 15–21 and 22 onwards.