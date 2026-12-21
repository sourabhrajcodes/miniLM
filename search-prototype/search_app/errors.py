"""Error types shared by the service and HTTP layers."""


class SearchError(Exception):
    code, status_code = "search_error", 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidInputError(SearchError): code = "invalid_input"
class AssetNotFoundError(SearchError): code, status_code = "asset_not_found", 404
class ForbiddenError(SearchError): code, status_code = "forbidden", 403
class VersionMismatchError(SearchError): code, status_code = "version_mismatch", 409
class ConfigError(SearchError): code, status_code = "config_error", 500
class PersistenceError(SearchError): code, status_code = "persistence_error", 500
class EncoderError(SearchError): code, status_code = "encoder_error", 500
class EncoderDependencyError(EncoderError): code, status_code = "encoder_dependency_missing", 503
