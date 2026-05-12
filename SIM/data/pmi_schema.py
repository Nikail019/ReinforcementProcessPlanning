from config import OPERATION_TYPES


class PMIToken:
    """
    Maps PMI attribute combinations to required machining operation types.
    """

    OPERATION_REQUIREMENT = {
        "H6": "FINISHING",
        "H9": "SEMI_FINISHING",
        "H12": "ROUGHING",
        "NONE": "ROUGHING",
    }

    FINISH_REQUIREMENT = {
        "Ra0.8": "FINISHING",
        "Ra3.2": "SEMI_FINISHING",
        "Ra6.3": "ROUGHING",
        "NONE": "ROUGHING",
    }

    @staticmethod
    def required_operation(tolerance_class: str, surface_finish: str) -> str:
        tolerance_req = PMIToken.OPERATION_REQUIREMENT.get(
            tolerance_class, "ROUGHING"
        )
        finish_req = PMIToken.FINISH_REQUIREMENT.get(surface_finish, "ROUGHING")
        rank = OPERATION_TYPES
        return (
            tolerance_req
            if rank[tolerance_req] >= rank[finish_req]
            else finish_req
        )

    @staticmethod
    def operation_satisfies_pmi(
        operation_type: str, tolerance_class: str, surface_finish: str
    ) -> bool:
        required = PMIToken.required_operation(tolerance_class, surface_finish)
        return OPERATION_TYPES[operation_type] >= OPERATION_TYPES[required]

