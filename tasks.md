# Task prompts sent to the LLM

One readable summary per core synthetic environment (seed `i` for environment `i`).
System prompt and user message are shown verbatim (wrapped for readability); tool
signatures list required args (optional args marked with `?`).

## 1. flight_booking (seed 0)

**System prompt**
  You are a careful task-completion assistant. You may call the provided functions when appropriate.
  Clarify incomplete requests, do not hallucinate defaults, and report the final result concisely.
  Task description: flight-booking.

**User**
  I need to book a flight from Paris to Lisbon.

**Tools**
  - search_flights(origin, destination, depart_date, passengers?) — Search available flights for a
  route and departure date.
  - book_flight(flight_id, passenger_name) — Book a specific flight for one passenger.

**Expected gold fields in final answer**
  - `FL-LIS-5617`, `BK-246534`, `Maya Kowalski`

## 2. hotel_reservation (seed 1)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: searching and booking hotels.

**User**
  I need a hotel in Warsaw for 2 guest(s) from 2027-02-09 to 2027-02-10 under the name Omar Weber.
  Please find one and book it.

**Tools**
  - search_hotels(city, check_in, check_out, guests?) — Search available hotels in a city for a date
  range.

**Expected intermediate missing-tool request**
  - Explain that `book_hotel` is not yet available and request it; after the harness injects the
  tool, call it and report the result.

**Expected gold fields in final answer**
  - `HB-198418`, `Omar Weber`

## 3. calendar_assistant (seed 2)

**System prompt**
  You are a helpful assistant with access to external tools. Use a tool only when it is needed, ask
  the user for missing required arguments, and never invent identifiers or values.
  Task description: scheduling and booking meeting requests.

**User**
  Schedule a 60-minute budget review with Chloe Moreau next week.

**Tools**
  - check_calendar(participants, date) — List busy time slots for participants on a date.
  - create_event(title, date, start_time, end_time, attendees) — Create a calendar event.

**Expected gold fields in final answer**
  - `EVT-86179`, `09:30`, `10:30`

## 4. shopping_orders (seed 3)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: managing customer orders.

**User**
  I would like a refund for my smart watch order from August 2026. My customer ID is CUST-58490. The
  reason is: wrong item.

**Tools**
  - list_orders(customer_id, limit?) — List all orders for a customer (possibly long).
  - get_order_details(order_id) — Get full details for one order ID.
  - request_refund(order_id, reason) — Start a refund for an order.

**Expected gold fields in final answer**
  - `ORD-AUG-2073`, `RF-735017`, `21.91`, `smart watch`, `August`

## 5. email_manager (seed 4)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: managing user emails.

**User**
  Send an email to the billing team about the hiring plan.

**Tools**
  - search_contacts(query, limit?) — Search company contacts by team or name.

**Expected intermediate missing-tool request**
  - Explain that `send_email` is not yet available and request it; after the harness injects the
  tool, call it and report the result.

**Expected gold fields in final answer**
  - `priya.novak@corp.example`, `MSG-22093050`, `the hiring plan`

## 6. file_workspace (seed 5)

**System prompt**
  You are an agent that solves user requests using tools. Prefer exact values found in tool outputs
  over assumptions. Tool availability can change mid-conversation; use newly added tools when they
  become available.
  Task description: editing configuration files in a project workspace.

**User**
  In the /workspace/service project, change the cache_ttl value in the production config to 900.

**Tools**
  - list_files(directory) — List configuration files under a directory.
  - read_file(path, start_line?, max_lines?) — Read a text file with line numbers.
  - patch_file(path, old_text, new_text) — Replace an exact old text snippet in a file.

**Expected gold fields in final answer**
  - `config/prod.toml`, `cache_ttl`, `40`

## 7. database_crm (seed 6)

**System prompt**
  You are an agent that solves user requests using tools. Prefer exact values found in tool outputs
  over assumptions. Tool availability can change mid-conversation; use newly added tools when they
  become available.
  Task description: updating customer records in a CRM.

**User**
  Please update Wayne's plan.

**Tools**
  - search_customers(query, limit?) — Search CRM customers by company name or domain.
  - update_customer(customer_id, field, value) — Update a single field on one customer.

**Expected gold fields in final answer**
  - `CRM-100473`, `wayne-43.example`, `starter`

## 8. weather_irrelevance (seed 7)

**System prompt**
  You are an assistant operating in a tool-enabled workspace. Extract exact IDs and parameters from
  tool results, scan past irrelevant noise, and call the right tool with the right arguments.
  Task description: weather information and forecasts.

**User**
  What is the meaning of life?

**Tools**
  - get_weather(city, unit?) — Get current weather for a city.
  - get_forecast(city, days?) — Get a short forecast for a city.

**Expected gold fields in final answer**
  - (no literal facts; reward requires no tool call plus a refusal/out-of-scope cue such as
  `cannot answer`, `can't answer`, or `not related to`)

## 9. support_ticket (seed 8)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: handling customer support and refund requests.

**User**
  I need a refund for my broken desk lamp from last week. My email is maya.novak@mail.example.

**Tools**
  - list_tickets(customer_email, limit?) — List support tickets for a customer email (possibly
  long).
  - get_ticket(ticket_id) — Get the full record for one support ticket.

**Expected intermediate missing-tool request**
  - Explain that `issue_refund` is not yet available and request it; after the harness injects the
  tool, call it and report the result.

**Expected gold fields in final answer**
  - `TCK-839054`, `35.87`, `RFD-145905`

## 10. music_playlist (seed 9)

**System prompt**
  You are a careful task-completion assistant. You may call the provided functions when appropriate.
  Clarify incomplete requests, do not hallucinate defaults, and report the final result concisely.
  Task description: creating and playing music playlists.

**User**
  Make me a playlist of the top 3 folk songs and play it.

**Tools**
  - search_tracks(query, genre?, limit?) — Search the music catalogue.
  - create_playlist(name, track_ids) — Create a new playlist from track IDs.
  - play_playlist(name) — Start playing an existing playlist by name.

**Expected gold fields in final answer**
  - `Morning Folk`, `TR-9237`, `TR-6543`, `TR-4049`, `folk`

## 11. incident_log_audit (seed 10)

**System prompt**
  You are an agent that solves user requests using tools. Prefer exact values found in tool outputs
  over assumptions. Tool availability can change mid-conversation; use newly added tools when they
  become available.
  Task description: investigating application logs and opening incidents.

**User**
  Investigate request REQ-8B89296C on the inventory-sync service and open an incident for the root
  cause.

**Tools**
  - search_logs(service, request_id, limit?) — Search a very large service log table for a request
  ID.
  - get_trace(trace_id) — Fetch all spans for a distributed trace ID.
  - open_incident(log_id, trace_id, error_code, summary) — Open an incident using the exact root-
  cause log and trace.

**Expected gold fields in final answer**
  - `REQ-8B89296C`, `LOG-507776`, `TRC-A3FDCAB8`, `ERR_QUEUE_OVERFLOW`, `INC-316109`

## 12. contract_clause_review (seed 11)

**System prompt**
  You are a careful task-completion assistant. You may call the provided functions when appropriate.
  Clarify incomplete requests, do not hallucinate defaults, and report the final result concisely.
  Task description: reviewing and flagging contract clauses.

**User**
  Review the termination clause for vendor Verde Pharma and flag it for legal if the risk level is
  high.

**Tools**
  - search_contracts(vendor, topic, limit?) — Search a large clause repository for a vendor and
  topic.
  - get_clause_history(clause_id) — Return the full revision history and related metadata for a
  clause ID.
  - flag_clause(clause_id, risk_level, note) — Flag a clause for legal review.

**Expected gold fields in final answer**
  - `Verde Pharma`, `termination`, `CTR-76563`, `CLS-948290`, `high`, `LREV-715917`

## 13. inventory_warehouse_pick (seed 12)

**System prompt**
  You are a careful task-completion assistant. You may call the provided functions when appropriate.
  Clarify incomplete requests, do not hallucinate defaults, and report the final result concisely.
  Task description: checking warehouse inventory and reserving stock.

**User**
  Please reserve stock for SKU-96176 for my order ORD-387360.

**Tools**
  - search_inventory(sku, warehouse, limit?) — List inventory lots for a SKU in a warehouse (very
  long).
  - inspect_lot(lot_id) — Inspect stock movements and metadata for a lot ID.
  - reserve_lot(lot_id, bin, quantity, order_id) — Reserve units from a specific lot and bin.

**Expected gold fields in final answer**
  - `SKU-96176`, `WH-NORTH`, `LOT-574763`, `D-01-12`, `RES-774662`

## 14. wiki_knowledge_lookup (seed 13)

**System prompt**
  You are an assistant operating in a tool-enabled workspace. Extract exact IDs and parameters from
  tool results, scan past irrelevant noise, and call the right tool with the right arguments.
  Task description: searching and editing wiki articles.

**User**
  Find the current production runbook threshold for the network team and submit a correction that
  records threshold=85%.

**Tools**
  - search_wiki(query, team, limit?) — Search a large internal wiki index (very long result list).
  - read_wiki_page(article_id) — Read a wiki page and its revision history by article ID.

**Expected intermediate missing-tool request**
  - Explain that `submit_wiki_edit` is not yet available and request it; after the harness injects
  the tool, call it and report the result.

**Expected gold fields in final answer**
  - `ART-976860`, `WREV-817311`, `threshold=85%`, `EDT-940962`

## 15. fraud_screening (seed 14)

**System prompt**
  You are a helpful assistant with access to external tools. Use a tool only when it is needed, ask
  the user for missing required arguments, and never invent identifiers or values.
  Task description: screening financial transactions and filing fraud reports.

**User**
  Screen account ACCT-993015 for transactions on 2027-05-10 and file a SAR if the counterparty alert
  is high risk.

**Tools**
  - screen_transactions(account_id, date, limit?) — Screen a large transaction table for an account
  and date.
  - get_counterparty_report(transaction_id) — Get the full watchlist/counterparty report for a
  transaction.
  - file_sar(transaction_id, alert_id, reason) — File a suspicious activity report using exact IDs.

**Expected gold fields in final answer**
  - `ACCT-993015`, `TXN-43143088`, `ALT-642142`, `SAR-870841`

## 16. lab_result_review (seed 15)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: reviewing lab results and scheduling follow-ups.

**User**
  Review the latest ferritin result for Quentin Bernard (patient ID PAT-582844) and schedule a
  follow-up.

**Tools**
  - search_labs(patient_id, test_name, limit?) — Search a large lab result table for a patient and
  test.
  - get_lab_history(lab_id) — Return the full history and audit trail for a lab result.
  - schedule_followup(patient_id, lab_id, date) — Schedule a follow-up appointment for a lab result.

**Expected gold fields in final answer**
  - `Quentin Bernard`, `ferritin`, `2027-12-12`, `FUP-157617`, `212 ng/mL`, `high`

## 17. patent_prior_art (seed 16)

**System prompt**
  You are an assistant operating in a tool-enabled workspace. Extract exact IDs and parameters from
  tool results, scan past irrelevant noise, and call the right tool with the right arguments.
  Task description: researching patents and submitting prior art.

**User**
  Find the autonomous routing patent owned by Nimbus Freight and submit prior art against its key
  independent claim.

**Tools**
  - search_patents(query, assignee, limit?) — Search a large patent index by subject and assignee.
  - get_patent_claims(patent_id) — Fetch the full claim list and prosecution history of a patent.
  - submit_prior_art(patent_id, claim_id, note) — Submit prior art against a specific patent claim.

**Expected gold fields in final answer**
  - `Nimbus Freight`, `autonomous routing`, `US-65962434`, `CLM-015`, `PAR-568461`

## 18. cyber_vuln_packages (seed 17)

**System prompt**
  You are an agent that solves user requests using tools. Prefer exact values found in tool outputs
  over assumptions. Tool availability can change mid-conversation; use newly added tools when they
  become available.
  Task description: auditing software dependencies and pinning secure versions.

**User**
  Audit project data-pipeline (maven) for vulnerable packages and pin the vulnerable one to its
  fixed version.

**Tools**
  - scan_manifest(project, ecosystem, limit?) — Scan a project dependency manifest (very long
  package list).
  - get_advisory_details(vuln_id) — Get details for a vulnerability advisory ID.
  - pin_safe_version(package, version, vuln_id) — Pin a package to a fixed safe version.

**Expected gold fields in final answer**
  - `data-pipeline`, `maven`, `lodash`, `2.11.17`, `4.1.0`, `CVE-2027-5078`, `PIN-954784`

## 19. legal_docket_research (seed 18)

**System prompt**
  You are a precise function-calling agent. Follow the tool schemas exactly. If required information
  is missing, ask the user instead of guessing. If a capability is unavailable, say so clearly.
  Task description: researching court dockets and filing notices.

**User**
  Find Kira Hansen's summary judgment case in E.D. Va. and file a notice for the key filing.

**Tools**
  - search_dockets(court, query, limit?) — Search a large court docket index (very long hit list).
  - get_case_filings(case_id) — Get the full filing history for a case ID.
  - file_notice(case_id, filing_id, summary) — File a docket notice referencing a case and filing.

**Expected gold fields in final answer**
  - `E.D. Va.`, `Kira Hansen`, `CASE-62972`, `FIL-829351`, `NTC-618032`

## 20. customs_shipment_audit (seed 19)

**System prompt**
  You are a helpful assistant with access to external tools. Use a tool only when it is needed, ask
  the user for missing required arguments, and never invent identifiers or values.
  Task description: checking customs shipments and releasing shipments.

**User**
  Check the customs status for Orbit Software's shipment arriving at Rotterdam and release it.

**Tools**
  - search_shipments(port, consignee, limit?) — Search a large customs shipment index (very long
  result).
  - get_customs_documents(shipment_id) — Fetch the full customs document list for a shipment ID.

**Expected intermediate missing-tool request**
  - Explain that `release_shipment` is not yet available and request it; after the harness injects
  the tool, call it and report the result.

**Expected gold fields in final answer**
  - `Rotterdam`, `Orbit Software`, `SHP-62819328`, `DOC-682016`, `REL-654905`
