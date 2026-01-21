# from pydantic import BaseModel
# from pydantic import Field
# from pydantic import ConfigDict
# from pydantic import field_validator
# from typing import List


# class IrisRequest(BaseModel):
#     model_config = ConfigDict(populate_by_name=True)
#     sepal_length: float = Field(alias="sepal length (cm)")
#     sepal_width: float = Field(alias="sepal width (cm)")
#     petal_length: float = Field(alias="petal length (cm)")
#     petal_width: float = Field(alias="petal width (cm)")

#     def get_feature_values(self) -> List[float]:
#         """
#         Get the feature values as a list.
#         """
#         return [
#             self.sepal_length,
#             self.sepal_width,
#             self.petal_length,
#             self.petal_width,
#         ]

#     def get_feature_names(self) -> List[str]:
#         """
#         Get the feature names as a list.
#         """
#         return [
#             "sepal length (cm)",
#             "sepal width (cm)",
#             "petal length (cm)",
#             "petal width (cm)",
#         ]


# class IrisResponse(BaseModel):
#     species: int = Field(description="Predicted species of the iris flower")
#     confidence: float = Field(description="Confidence score of the prediction")

#     @field_validator("species")
#     @classmethod
#     def map_int_to_species(cls, species_id: int) -> str:
#         species_map = {0: "setosa", 1: "versicolor", 2: "virginica"}

#         if species_id not in species_map:
#             raise ValueError(f"Invalid species_id: {species_id}. Must be 0, 1, or 2.")
#         return species_map.get(species_id)


from pydantic import BaseModel, Field
from typing import Optional

# class IrisRequest(BaseModel):
#     sepal_length: float = Field(..., ge=0, description="Sepal length in cm")
#     sepal_width: float = Field(..., ge=0, description="Sepal width in cm") 
#     petal_length: float = Field(..., ge=0, description="Petal length in cm")
#     petal_width: float = Field(..., ge=0, description="Petal width in cm")

# class IrisResponse(BaseModel):
#     prediction: int = Field(..., ge=0, le=2, description="Predicted class (0=setosa, 1=versicolor, 2=virginica)")
#     confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
#     probabilities: list[float] = Field(..., description="Class probabilities")

# from pydantic import BaseModel, Field
# from typing import Optional

# class IrisRequest(BaseModel):
#     # ✅ Support BOTH formats
#     sepal_length: float = Field(..., alias="sepal length (cm)", ge=0)
#     sepal_width: float = Field(..., alias="sepal width (cm)", ge=0)
#     petal_length: float = Field(..., alias="petal length (cm)", ge=0)
#     petal_width: float = Field(..., alias="petal width (cm)", ge=0)
    
#     def get_feature_values(self) -> list[float]:
#         return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]

# class IrisResponse(BaseModel):
#     prediction: int = Field(..., ge=0, le=2)
#     confidence: float = Field(..., ge=0, le=1)
#     probabilities: list[float] = Field(...)
    

# # In schemas.py - add this method
# def get_feature_values(self) -> list[float]:
#     return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]
# IrisRequest.get_feature_values = get_feature_values  # Class method
from pydantic import BaseModel, Field
from typing import Optional

class IrisRequest(BaseModel):
    sepal_length: float = Field(..., alias="sepal length (cm)", ge=0)
    sepal_width: float = Field(..., alias="sepal width (cm)", ge=0)
    petal_length: float = Field(..., alias="petal length (cm)", ge=0)
    petal_width: float = Field(..., alias="petal width (cm)", ge=0)
    
    def get_feature_values(self) -> list[float]:
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]

class IrisResponse(BaseModel):
    prediction: int = Field(..., ge=0, le=2)
    species: str = Field(..., description="Predicted species name")
    confidence: float = Field(..., ge=0, le=1)
    probabilities: list[float] = Field(...)
