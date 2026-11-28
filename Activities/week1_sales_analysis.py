
import pandas as pd


def analyse_sales():
    sales = pd.DataFrame({
        "month": ["January", "February", "March", "April", "May", "June"],
        "revenue": [80000, 85000, 82000, 95000, 110000, 130000],
        "products_sold": [400, 420, 410, 450, 500, 550]
    })

    total_revenue = sales["revenue"].sum()
    average_revenue = sales["revenue"].mean()
    total_products = sales["products_sold"].sum()

    highest = sales.iloc[0]
    lowest = sales.iloc[0]

    for row in sales.itertuples():
        if row.revenue > highest["revenue"]:
            highest = sales.iloc[row.Index]

        if row.revenue < lowest["revenue"]:
            lowest = sales.iloc[row.Index]

    sales["average_per_product"] = (
        sales["revenue"] / sales["products_sold"]
    )

    revenue_growth = (
        (sales.iloc[-1]["revenue"] - sales.iloc[0]["revenue"])
        / sales.iloc[0]["revenue"] * 100
    )

    print(f"Total revenue: NZ${total_revenue:,.2f}")
    print(f"Average monthly revenue: NZ${average_revenue:,.2f}")
    print(f"Highest revenue: {highest['month']} - NZ${highest['revenue']:,.2f}")
    print(f"Lowest revenue: {lowest['month']} - NZ${lowest['revenue']:,.2f}")
    print(f"Total products sold: {total_products}")
    print("\nAverage revenue per product:")

    for row in sales.itertuples():
        print(f"{row.month}: NZ${row.average_per_product:.2f}")

    print(f"\nRevenue growth: {revenue_growth:.2f}%")

    for i in range(1, len(sales)):
        previous = sales.iloc[i - 1]
        current = sales.iloc[i]

        change = current["revenue"] - previous["revenue"]
        percentage = change / previous["revenue"] * 100

        if change < 0:
            print(f"{current['month']}: Revenue decreased by NZ${abs(change):,.2f} ({percentage:.2f}%).")

    feb_mar_change = sales.iloc[2]["revenue"] - sales.iloc[1]["revenue"]
    feb_mar_percentage = feb_mar_change / sales.iloc[1]["revenue"] * 100

    print(f"\nFebruary to March change: NZ${feb_mar_change:,.2f}")
    print(f"Percentage change: {feb_mar_percentage:.2f}%")

    if sales.iloc[-1]["products_sold"] > sales.iloc[0]["products_sold"]:
        print("Products sold increased from January to June.")
    else:
        print("Products sold did not increase from January to June.")

    if sales.iloc[-1]["average_per_product"] > sales.iloc[0]["average_per_product"]:
        print("Average revenue per product increased from January to June.")
    else:
        print("Average revenue per product did not increase from January to June.")

    print("\nKey findings:")
    print(f"1. Total revenue was NZ${total_revenue:,.2f}.")
    print(f"2. June had the highest revenue of NZ${highest['revenue']:,.2f}.")
    print(f"3. Revenue increased by {revenue_growth:.2f}% from January to June.")


analyse_sales()