"""Commercial transaction, contract and payment subgraph."""

COMMERCE_CONSTRAINTS = [
    "CREATE CONSTRAINT transaction_key IF NOT EXISTS FOR (n:CommercialTransaction) REQUIRE n.transaction_key IS UNIQUE",
    "CREATE CONSTRAINT contract_id IF NOT EXISTS FOR (n:Contract) REQUIRE n.contract_id IS UNIQUE",
    "CREATE CONSTRAINT payment_id IF NOT EXISTS FOR (n:Payment) REQUIRE n.payment_id IS UNIQUE",
    "CREATE CONSTRAINT allocation_id IF NOT EXISTS FOR (n:PaymentAllocation) REQUIRE n.allocation_id IS UNIQUE",
    "CREATE CONSTRAINT business_event_id IF NOT EXISTS FOR (n:BusinessEvent) REQUIRE n.event_id IS UNIQUE",
]

COMMERCE_INDEXES = [
    "CREATE INDEX transaction_date_idx IF NOT EXISTS FOR (n:CommercialTransaction) ON (n.transaction_date)",
    "CREATE INDEX payment_date_idx IF NOT EXISTS FOR (n:Payment) ON (n.payment_date)",
]

CYPHER_MERGE_TRANSACTIONS = """
UNWIND $rows AS row
MERGE (tx:CommercialTransaction {transaction_key: row.transaction_key})
SET tx.transaction_type = row.transaction_type,
    tx.transaction_date = date(row.transaction_date),
    tx.currency = row.currency,
    tx.total_amount = row.total_amount
WITH row, tx
MATCH (seller:Company {tax_id: row.seller_tax_id})
MERGE (seller)-[:SELLER_IN]->(tx)
FOREACH (_ IN CASE WHEN row.buyer_tax_id IS NULL THEN [] ELSE [1] END |
  MERGE (buyer:Company {tax_id: row.buyer_tax_id})
  MERGE (buyer)-[:BUYER_IN]->(tx))
FOREACH (invoice_key IN coalesce(row.invoice_keys, []) |
  MERGE (invoice:Invoice {invoice_key: invoice_key})
  MERGE (tx)-[:DOCUMENTED_BY]->(invoice))
"""

# Each row updates one stable allocation_id and its single transaction target.
# Other allocation IDs on the same payment remain valid independent settlements.
CYPHER_MERGE_PAYMENTS = """
UNWIND $rows AS row
MATCH (tx:CommercialTransaction {transaction_key: row.transaction_key})
MERGE (payment:Payment {payment_id: row.payment_id})
SET payment.payment_date = date(row.payment_date),
    payment.amount = row.amount,
    payment.currency = coalesce(row.currency, 'VND'),
    payment.method = coalesce(row.method, 'TM/CK'),
    payment.reference = row.reference,
    payment.from_account_number = coalesce(row.from_account_number, row.from_account),
    payment.to_account_number = coalesce(row.to_account_number, row.to_account),
    payment.has_unresolved_account = false,
    payment.unresolved_from_account = null,
    payment.unresolved_to_account = null
WITH row, tx, payment
OPTIONAL MATCH (payment)-[stale:FROM_ACCOUNT|TO_ACCOUNT]->()
DELETE stale
WITH DISTINCT row, tx, payment
MERGE (payment)-[:SETTLES]->(tx)
MERGE (allocation:PaymentAllocation {allocation_id: row.allocation_id})
SET allocation.allocated_amount = coalesce(row.allocated_amount, row.amount)
MERGE (payment)-[:HAS_ALLOCATION]->(allocation)
WITH row, tx, payment, allocation
OPTIONAL MATCH (allocation)-[stale_allocation:ALLOCATED_TO]->()
DELETE stale_allocation
WITH DISTINCT row, tx, payment, allocation
MERGE (allocation)-[:ALLOCATED_TO]->(tx)
WITH row, payment
OPTIONAL MATCH (payment)-[stale_settlement:SETTLES]->(settled_tx:CommercialTransaction)
WHERE NOT EXISTS {
  MATCH (payment)-[:HAS_ALLOCATION]->(:PaymentAllocation)-[:ALLOCATED_TO]->(settled_tx)
}
DELETE stale_settlement
WITH DISTINCT row, payment
OPTIONAL MATCH (src:BankAccount {account_number: coalesce(row.from_account_number, row.from_account)})
FOREACH (_ IN CASE WHEN src IS NOT NULL THEN [1] ELSE [] END |
  MERGE (payment)-[:FROM_ACCOUNT]->(src))
FOREACH (_ IN CASE WHEN coalesce(row.from_account_number, row.from_account) IS NOT NULL AND src IS NULL THEN [1] ELSE [] END |
  SET payment.has_unresolved_account = true,
      payment.unresolved_from_account = coalesce(row.from_account_number, row.from_account))
WITH row, payment
OPTIONAL MATCH (dst:BankAccount {account_number: coalesce(row.to_account_number, row.to_account)})
FOREACH (_ IN CASE WHEN dst IS NOT NULL THEN [1] ELSE [] END |
  MERGE (payment)-[:TO_ACCOUNT]->(dst))
FOREACH (_ IN CASE WHEN coalesce(row.to_account_number, row.to_account) IS NOT NULL AND dst IS NULL THEN [1] ELSE [] END |
  SET payment.has_unresolved_account = true,
      payment.unresolved_to_account = coalesce(row.to_account_number, row.to_account))
"""

CYPHER_MERGE_BUSINESS_EVENTS = """
UNWIND $rows AS row
MERGE (event:BusinessEvent {event_id: row.event_id})
SET event.event_type = row.event_type,
    event.occurred_at = datetime(row.occurred_at),
    event.status = row.status,
    event.amount = row.amount
WITH row, event
MATCH (tx:CommercialTransaction {transaction_key: row.transaction_key})
MERGE (tx)-[:HAS_EVENT]->(event)
"""
