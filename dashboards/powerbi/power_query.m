// Power Query (M) for each table. Set the parameter DataFolder to the absolute
// path of dashboards/powerbi/data (Home > Manage Parameters > New Parameter).

// ---- fact_account ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\fact_account.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"client_id", Int64.Type}, {"limit_bal", type number}, {"default_next_month", Int64.Type}})
in
    Typed

// ---- fact_statement ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\fact_statement.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"client_id", Int64.Type}, {"month_key", Int64.Type}, {"pay_status", Int64.Type},
        {"bill_amt", type number}, {"pay_amt", type number}}),
    StatusGroup = Table.AddColumn(Typed, "status_group", each
        if [pay_status] <= -1 then "Paid / no use"
        else if [pay_status] = 0 then "Revolving"
        else if [pay_status] <= 2 then "1-2 months late"
        else "3+ months late", type text)
in
    StatusGroup

// ---- dim_client ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_client.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"client_id", Int64.Type}, {"sex", type text}, {"education_key", Int64.Type},
        {"marriage_key", Int64.Type}, {"age", Int64.Type}, {"age_band", type text}})
in
    Typed

// ---- dim_month ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_month.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"month_key", Int64.Type}, {"month_start", type date}, {"month_label", type text}})
in
    Typed

// ---- dim_education / dim_marriage (same pattern) ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\dim_education.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {{"education_key", Int64.Type}, {"education_name", type text}})
in
    Typed

// ---- fact_score ----
let
    Source = Csv.Document(File.Contents(DataFolder & "\fact_score.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"client_id", Int64.Type}, {"predicted_pd", type number}, {"risk_tier", type text}, {"flagged", Int64.Type}}),
    TierOrder = Table.AddColumn(Typed, "tier_order", each
        List.PositionOf({"Low", "Medium", "High", "Very High"}, [risk_tier]), Int64.Type)
in
    TierOrder
