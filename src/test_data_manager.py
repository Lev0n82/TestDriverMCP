"""
Test Data Management System for TestDriver MCP.
Provides capabilities to generate synthetic test data.
"""

import structlog
from typing import Dict, Any, List, Optional
from faker import Faker

logger = structlog.get_logger()

class TestDataManager:
    """
    Manages test data generation and retrieval.
    """
    
    def __init__(self, locale: str = "en_US"):
        self.fake = Faker(locale)
        logger.info("TestDataManager initialized", locale=locale)
        
    def generate_user(self) -> Dict[str, Any]:
        """Generate a synthetic user profile."""
        return {
            "username": self.fake.user_name(),
            "email": self.fake.email(),
            "password": self.fake.password(length=12),
            "first_name": self.fake.first_name(),
            "last_name": self.fake.last_name(),
            "phone": self.fake.phone_number(),
            "address": self.fake.address().replace('\n', ', ')
        }
    
    def generate_product(self) -> Dict[str, Any]:
        """Generate a synthetic product."""
        return {
            "name": self.fake.catch_phrase(),
            "price": float(self.fake.random_int(min=10, max=1000)),
            "description": self.fake.paragraph(),
            "sku": self.fake.ean13()
        }
        
    def generate_order(self) -> Dict[str, Any]:
        """Generate a synthetic order."""
        return {
            "order_id": f"ORD-{self.fake.uuid4()[:8].upper()}",
            "customer_name": self.fake.name(),
            "items": [self.generate_product() for _ in range(self.fake.random_int(min=1, max=5))],
            "total_amount": float(self.fake.random_int(min=50, max=5000)),
            "status": self.fake.random_element(elements=("pending", "shipped", "delivered", "cancelled")),
            "created_at": self.fake.date_time_this_year().isoformat()
        }

    def generate_transaction(self) -> Dict[str, Any]:
        """Generate a synthetic financial transaction."""
        return {
            "transaction_id": f"TXN-{self.fake.uuid4()[:12].upper()}",
            "amount": float(self.fake.pydecimal(left_digits=4, right_digits=2, positive=True)),
            "currency": self.fake.currency_code(),
            "method": self.fake.random_element(elements=("credit_card", "paypal", "bank_transfer", "crypto")),
            "status": self.fake.random_element(elements=("success", "pending", "failed")),
            "timestamp": self.fake.date_time_this_month().isoformat()
        }

    def generate_custom(self, schema: Dict[str, str]) -> Dict[str, Any]:
        """
        Generate custom data based on a schema mapping.
        
        Args:
            schema: Mapping of field names to Faker provider names (e.g., {"name": "name", "email": "email"})
        """
        result = {}
        for field, provider in schema.items():
            try:
                # Get the provider method from Faker
                provider_method = getattr(self.fake, provider)
                result[field] = provider_method()
            except AttributeError:
                logger.warning("Unknown faker provider", provider=provider)
                result[field] = None
        return result
        
    def generate_data(self, data_type: str, count: int = 1, schema: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """
        Generate a list of synthetic data items.
        
        Args:
            data_type: Type of data to generate ('user', 'product', 'order', 'transaction', 'custom')
            count: Number of items to generate
            schema: Custom schema for 'custom' data type
            
        Returns:
            List of generated data items
        """
        generators = {
            "user": self.generate_user,
            "product": self.generate_product,
            "order": self.generate_order,
            "transaction": self.generate_transaction,
            "custom": lambda: self.generate_custom(schema or {})
        }
        
        if data_type not in generators:
            raise ValueError(f"Unknown data type: {data_type}")
            
        generator = generators[data_type]
        return [generator() for _ in range(count)]

# Global instance
data_manager = TestDataManager()
