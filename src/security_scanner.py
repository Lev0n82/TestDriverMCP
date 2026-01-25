"""
Security Scanner for TestDriver MCP.
Provides basic security testing capabilities.
"""

import structlog
import requests
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

logger = structlog.get_logger()

class SecurityScanner:
    """
    Performs security checks on target URLs.
    """
    
    def __init__(self, zap_url: Optional[str] = None, zap_api_key: Optional[str] = None):
        self.zap_url = zap_url
        self.zap_api_key = zap_api_key
        logger.info("SecurityScanner initialized", zap_enabled=bool(zap_url))
        
    def scan_headers(self, url: str) -> Dict[str, Any]:
        """
        Check for missing security headers.
        """
        logger.info("Scanning headers", url=url)
        try:
            response = requests.get(url, timeout=10)
            headers = response.headers
            
            missing_headers = []
            security_headers = [
                "Strict-Transport-Security",
                "Content-Security-Policy",
                "X-Frame-Options",
                "X-Content-Type-Options",
                "Referrer-Policy"
            ]
            
            for header in security_headers:
                if header not in headers:
                    missing_headers.append(header)
                    
            score = 100 - (len(missing_headers) * 20)
            
            return {
                "url": url,
                "score": max(0, score),
                "missing_headers": missing_headers,
                "status": "pass" if score > 80 else "fail"
            }
            
        except Exception as e:
            logger.error("Header scan failed", error=str(e))
            return {
                "url": url,
                "error": str(e),
                "status": "error"
            }

    def run_zap_scan(self, url: str) -> Dict[str, Any]:
        """
        Trigger a ZAP scan if configured.
        """
        if not self.zap_url:
            return {"status": "skipped", "message": "ZAP not configured"}
            
        try:
            from zapv2 import ZAPv2
            zap = ZAPv2(proxies={'http': self.zap_url, 'https': self.zap_url}, apikey=self.zap_api_key)
            
            logger.info("Starting ZAP spider", url=url)
            scan_id = zap.spider.scan(url)
            
            # Wait for spider to finish
            import time
            while int(zap.spider.status(scan_id)) < 100:
                time.sleep(1)
                
            logger.info("Starting ZAP active scan", url=url)
            scan_id = zap.ascan.scan(url)
            while int(zap.ascan.status(scan_id)) < 100:
                time.sleep(5)
                
            alerts = zap.core.alerts(baseurl=url)
            
            return {
                "status": "success",
                "url": url,
                "alerts_count": len(alerts),
                "alerts": alerts[:10] # Return top 10 alerts
            }
        except Exception as e:
            logger.error("ZAP scan failed", error=str(e))
            return {
                "status": "error",
                "error": str(e)
            }

# Global instance
scanner = SecurityScanner()
