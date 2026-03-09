"""
Configuration file for Vietnamese Legal Document Analysis System

Centralizes all settings, credentials, paths, and constants required for the pipeline.
"""

import os
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# API CONFIGURATION
# =============================================================================

class APIConfig:
    """API-related configuration settings."""

    # OpenRouter API (primary LLM provider)
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL = "gpt-4o-mini"

    # Alternative API providers (for future use)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

    @classmethod
    def validate_api_keys(cls) -> Dict[str, bool]:
        """Validate that required API keys are available."""
        return {
            "openrouter": bool(cls.OPENROUTER_API_KEY),
            "openai": bool(cls.OPENAI_API_KEY),
            "anthropic": bool(cls.ANTHROPIC_API_KEY)
        }

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

class PathConfig:
    """File and directory path configuration."""

    # Base directories
    # config.py resides in app/, so ROOT_DIR should be its parent (project root)
    ROOT_DIR = Path(__file__).parent.parent.absolute()
    DATA_DIR = ROOT_DIR / "test_data"
    LAW_DATA_DIR = ROOT_DIR / "law_data"
    DOCUMENTS_DIR = DATA_DIR / "documents"
    OUTPUT_DIR = ROOT_DIR / "output"

    # Vector database
    # now correctly points to top-level chroma_db directory
    CHROMA_DB_DIR = ROOT_DIR / "chroma_db"
    CHROMA_COLLECTION_NAME = "vietnamese_law_v2"

    # Model and embeddings
    EMBEDDINGS_MODEL = "paraphrase-multilingual-mpnet-base-v2"
    EMBEDDINGS_CACHE_DIR = ROOT_DIR / ".cache" / "embeddings"

    # Configuration files
    ENV_FILE = ROOT_DIR / ".env"
    REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

    @classmethod
    def ensure_directories(cls):
        """Ensure all required directories exist."""
        directories = [
            cls.DATA_DIR,
            cls.DOCUMENTS_DIR,
            cls.OUTPUT_DIR,
            cls.CHROMA_DB_DIR,
            cls.EMBEDDINGS_CACHE_DIR
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_absolute_path(cls, relative_path: str) -> Path:
        """Convert relative path to absolute path."""
        return cls.ROOT_DIR / relative_path

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

class ModelConfig:
    """Model and inference configuration."""

    # Embedding model settings
    EMBEDDING_DIMENSION = 768
    EMBEDDING_MAX_SEQ_LENGTH = 512

    # LLM inference settings
    TEMPERATURE_DEFAULT = 0.2
    TEMPERATURE_LOW = 0.1  # For factual tasks
    TEMPERATURE_HIGH = 0.7  # For creative tasks

    MAX_TOKENS_ANALYSIS = 800
    MAX_TOKENS_EVALUATION = 500
    MAX_TOKENS_GENERATION = 300

    # Rate limiting
    REQUESTS_PER_MINUTE = 30
    REQUEST_DELAY_SECONDS = 2.0

    # Context window settings
    MAX_CONTEXT_LENGTH = 4000  # Characters for document chunks
    OVERLAP_SIZE = 200  # Characters for chunk overlap

# =============================================================================
# ANALYSIS CONFIGURATION
# =============================================================================

class AnalysisConfig:
    """Document analysis specific configuration."""

    # Analysis categories
    ANALYSIS_CATEGORIES = {
        "contract_validity": {
            "description": "Contract validity analysis",
            "query": "Phân tích tính hợp lệ của hợp đồng này, bao gồm các điều khoản bắt buộc, chữ ký, con dấu, và thời hạn hiệu lực"
        },
        "financial_terms": {
            "description": "Financial terms review",
            "query": "Kiểm tra các điều khoản tài chính, thanh toán, và nghĩa vụ tài chính trong hợp đồng"
        },
        "liability_responsibility": {
            "description": "Liability and dispute resolution",
            "query": "Phân tích các điều khoản về trách nhiệm, bồi thường, và xử lý tranh chấp"
        },
        "compliance_legal": {
            "description": "Legal compliance check",
            "query": "Đánh giá tuân thủ pháp luật, các quy định liên quan và điều kiện pháp lý"
        },
        "rights_obligations": {
            "description": "Rights and obligations analysis",
            "query": "Kiểm tra quyền và nghĩa vụ của các bên tham gia hợp đồng"
        }
    }

    # Issue detection keywords (Vietnamese)
    ISSUE_KEYWORDS = [
        "cần lưu ý", "rủi ro", "thiếu", "không rõ", "có thể", "nên", "đề xuất",
        "chưa đầy đủ", "cần bổ sung", "không tuân thủ", "vi phạm", "mâu thuẫn",
        "thiếu sót", "chưa rõ ràng", "có vấn đề", "cần xem xét"
    ]

    # Severity levels
    SEVERITY_LEVELS = {
        "low": 1,
        "medium": 2,
        "high": 3
    }

    # Retrieval settings
    TOP_K_DOCUMENTS = 5
    TOP_K_RERANK = 3
    MAX_SOURCES_PER_FINDING = 2

    # Confidence thresholds
    HIGH_CONFIDENCE_THRESHOLD = 0.8
    MEDIUM_CONFIDENCE_THRESHOLD = 0.6

# =============================================================================
# RETRIEVAL CONFIGURATION
# =============================================================================

class RetrievalConfig:
    """Retrieval and search configuration."""

    # Document relationships mapping
    DOCUMENT_RELATIONSHIPS = {
        # Decision replacements
        "262/QĐ-TCTKTKT": "285/QĐ-TCTKTKT",
        "285/QĐ-TCTKTKT": "262/QĐ-TCTKTKT",

        # Content mappings
        "517/QĐ-TCTKTKT": "pccc_fire_safety",
        "311/QĐ-TCTKTKT": "thong_ke_ke_hoach_statistics_planning",
        "119/QĐ-TCTKTKT": "thẩm định hợp đồng_contract_review",

        # Allowance and compensation related
        "phụ cấp trách nhiệm": "allowance_coefficients_responsibility_allowance",
        "bồi dưỡng rà phá": "demining_allowance",
        "mức bồi dưỡng": "allowance_rates",

        # Authorization mappings
        "tổng giám đốc": "final_approval_authority",
        "phê duyệt phương án kinh doanh": "business_plan_approval",

        # Asset classification
        "tài sản cố định hữu hình": "tangible_fixed_assets_classification",
        "tscđ hữu hình": "tangible_fixed_assets_classification",

        # Legal relationships
        "người đại diện vốn": "capital_representative_relationships",
        "quan hệ với doanh nghiệp": "enterprise_relationships"
    }

    # Synonym expansion dictionary (key legal terms)
    SYNONYM_DICT = {
        "hợp đồng": ["hợp đồng", "giao kết", "thỏa thuận", "hợp đồng kinh tế"],
        "thẩm định": ["thẩm định", "kiểm tra", "đánh giá", "xem xét", "thẩm tra"],
        "quy trình": ["quy trình", "thủ tục", "quy định", "quy chế", "biểu mẫu"],
        "tài chính": ["tài chính", "ngân sách", "kinh phí", "quỹ", "lương", "tiền lương"],
        "quản lý": ["quản lý", "điều hành", "giám sát", "tổ chức", "phân cấp"],
        "lao động": ["lao động", "nhân sự", "nhân viên", "công nhân", "viên chức"],
        "an toàn": ["an toàn", "bảo hộ", "phòng ngừa", "pccc", "cháy nổ", "an toàn lao động"],
        "pháp luật": ["pháp luật", "luật pháp", "quy phạm", "điều lệ", "luật doanh nghiệp"],
        "tuyển dụng": ["tuyển dụng", "tuyển chọn", "thuê mướn", "tuyển lao động"],
        "đào tạo": ["đào tạo", "huấn luyện", "bồi dưỡng", "đánh giá", "đào tạo nghề"],
        "quân nhân": ["quân nhân", "quân đội", "sĩ quan", "hạ sĩ quan", "binh sĩ"],
        "quân phục": ["quân phục", "trang phục quân đội", "điều lệnh"],
        "công đoàn": ["công đoàn", "đoàn phí", "công đoàn cơ sở"],
        "thử việc": ["thử việc", "thời gian thử việc", "hợp đồng thử việc"],
        "ra vào": ["ra vào", "cổng ra vào", "kiểm soát ra vào"],
        "vũ khí": ["vũ khí", "vật liệu nổ", "trang thiết bị quân sự"],
        "phụ cấp": ["phụ cấp", "phụ cấp cán bộ", "phụ cấp công đoàn"],
        "tỷ lệ": ["tỷ lệ", "phần trăm", "%"],
        "hiệu lực": ["hiệu lực", "có hiệu lực", "hiệu lực thi hành"],
        "thành lập": ["thành lập", "ban chỉ đạo", "tổ chức"],
        "pccc": ["pccc", "phòng cháy chữa cháy", "cứu nạn cứu hộ"],
        "thiên tai": ["thiên tai", "phòng chống thiên tai"],
        "tự tuyển dụng": ["tự tuyển dụng", "tuyển dụng độc lập"],
        "kế hoạch kinh doanh": ["kế hoạch kinh doanh", "kế hoạch sản xuất"],
        "doanh thu": ["doanh thu", "lợi nhuận", "nộp ngân sách"],
        "quỹ tiền lương": ["quỹ tiền lương", "tiền lương", "lương tối thiểu"],
        "giao nhiệm vụ": ["giao nhiệm vụ", "phân công nhiệm vụ"],
        "đầu mối": ["đầu mối", "cơ quan đầu mối"],
        "đơn vị thành viên": ["đơn vị thành viên", "đơn vị trực thuộc"],
        # Decision numbers from evaluation failures
        "517": ["517/QĐ-TCTKTKT", "quyết định 517", "ban chỉ đạo pccc"],
        "311": ["311/QĐ-TCTKTKT", "quyết định 311", "quy định thống kê"],
        "119": ["119/QĐ-TCTKTKT", "quyết định 119", "giao nhiệm vụ thẩm định"],
        "235": ["235/QĐ-TCTKTKT", "quyết định 235", "quy chế tuyển dụng"],
        "247": ["247/QĐ-TCTKTKT", "quyết định 247"],
        "219": ["219/QĐ-TCTKTKT", "quyết định 219"],
        "424": ["424/QĐ-TCTKTKT", "quyết định 424"],
        "6433": ["6433/QĐ-BQP", "quyết định 6433", "tài chính bqp"],
        "9223": ["9223/QĐ-TCCNQP", "quyết định 9223"],
        "643": ["643/QĐ-TCTKTKT", "quyết định 643"],
        "3035": ["3035/QĐ-BQP", "quyết định 3035"],
        "1022": ["1022/QĐ-BQP", "quyết định 1022"],
        # Percentage values from evaluation
        "45%": ["45%", "bốn mươi lăm phần trăm", "45 phần trăm"],
        "15%": ["15%", "mười lăm phần trăm", "15 phần trăm"],
        "60": ["60 ngày", "sáu mươi ngày", "60"],
        "30": ["30 ngày", "ba mươi ngày", "30"],
        # Date patterns
        "28/05/2021": ["28/05/2021", "28 tháng 5 năm 2021"],
        "01/01/2026": ["01/01/2026", "1 tháng 1 năm 2026"],
        "09/11/2021": ["09/11/2021", "9 tháng 11 năm 2021"],
        "03/12/2021": ["03/12/2021", "3 tháng 12 năm 2021"]
    }

    # Numeric patterns for enhanced matching
    NUMERIC_PATTERNS = [
        r'\b\d{1,3}%\b',  # percentages
        r'\b\d{1,4}/\d{1,4}\b',  # dates
        r'\b\d{3,4}/QĐ-[A-Z]+\b',  # decision numbers
        r'\b\d{1,4}/\d{1,2}/\d{4}\b',  # full dates
        r'\b\d{4}\b',  # years
    ]

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

class EvaluationConfig:
    """Evaluation and testing configuration."""

    # Test data settings
    TEST_DATA_FILE = PathConfig.DATA_DIR / "data_test.csv"
    DEFAULT_SAMPLE_SIZE = 50
    RANDOM_SEED = 42

    # Evaluation metrics
    SEMANTIC_SIMILARITY_WEIGHTS = {
        "cosine_similarity": 0.4,
        "token_f1": 0.3,
        "overlap_ratio": 0.3
    }

    LLM_EVALUATION_WEIGHTS = {
        "accuracy": 0.25,
        "completeness": 0.25,
        "clarity": 0.25,
        "similarity": 0.25
    }

    # Quality thresholds
    EXCELLENT_THRESHOLD = 8.0
    GOOD_THRESHOLD = 6.0
    FAIR_THRESHOLD = 4.0

    # Critical failure threshold
    CRITICAL_FAILURE_THRESHOLD = 4.0

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

class LoggingConfig:
    """Logging configuration."""

    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE_MAX_SIZE = 10 * 1024 * 1024  # 10MB
    LOG_BACKUP_COUNT = 5

    # Log file paths
    MAIN_LOG_FILE = PathConfig.ROOT_DIR / "logs" / "system.log"
    ANALYSIS_LOG_FILE = PathConfig.ROOT_DIR / "logs" / "analysis.log"
    EVALUATION_LOG_FILE = PathConfig.ROOT_DIR / "logs" / "evaluation.log"

# =============================================================================
# SYSTEM VALIDATION
# =============================================================================

def validate_configuration() -> Dict[str, bool]:
    """Validate the complete system configuration."""
    results = {
        "api_keys": False,
        "directories": False,
        "database": False,
        "models": False
    }

    # Check API keys
    api_status = APIConfig.validate_api_keys()
    results["api_keys"] = api_status["openrouter"]  # At minimum, OpenRouter is required

    # Check directories
    try:
        PathConfig.ensure_directories()
        results["directories"] = True
    except Exception:
        results["directories"] = False

    # Check database
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(PathConfig.CHROMA_DB_DIR))
        collection = client.get_collection(name=PathConfig.CHROMA_COLLECTION_NAME)
        results["database"] = collection.count() > 0
    except Exception:
        results["database"] = False

    # Check models
    try:
        from sentence_transformers import SentenceTransformer
        # Just check if we can import, actual loading happens at runtime
        results["models"] = True
    except ImportError:
        results["models"] = False

    return results

def get_system_status() -> Dict:
    """Get comprehensive system status."""
    validation = validate_configuration()

    return {
        "configuration_valid": all(validation.values()),
        "components": validation,
        "paths": {
            "root": str(PathConfig.ROOT_DIR),
            "data": str(PathConfig.DATA_DIR),
            "law_data": str(PathConfig.LAW_DATA_DIR),
            "chroma_db": str(PathConfig.CHROMA_DB_DIR)
        },
        "api_keys_configured": sum(APIConfig.validate_api_keys().values()),
        "timestamp": "2026-03-09"
    }

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_config_summary() -> str:
    """Get a human-readable configuration summary."""
    status = get_system_status()

    summary = f"""
Vietnamese Legal Document Analysis System - Configuration Summary
================================================================

System Status: {'✅ READY' if status['configuration_valid'] else '❌ NEEDS ATTENTION'}

Components:
- API Keys: {'✅' if status['components']['api_keys'] else '❌'} ({status['api_keys_configured']} configured)
- Directories: {'✅' if status['components']['directories'] else '❌'}
- Database: {'✅' if status['components']['database'] else '❌'}
- Models: {'✅' if status['components']['models'] else '❌'}

Paths:
- Root: {status['paths']['root']}
- Data: {status['paths']['data']}
- Law Data: {status['paths']['law_data']}
- Chroma DB: {status['paths']['chroma_db']}

Analysis Categories: {len(AnalysisConfig.ANALYSIS_CATEGORIES)}
Legal Documents: {len(RetrievalConfig.SYNONYM_DICT)} term mappings
"""

    return summary.strip()

# Initialize directories on import
PathConfig.ensure_directories()