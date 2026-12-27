package com.example.smart_disease_prediction_sys;


import retrofit2.Call;
import retrofit2.http.Body;
import retrofit2.http.POST;
import retrofit2.http.GET;
import java.util.List;
import java.util.Map;

public interface ApiService {
    @GET("/assessments")
    Call<List<AssessmentHistory>> history();

    @POST("/predict")
    Call<PredictionApiResponse> predictDisease(@Body Map<String, Object> patientData);

    @POST("/login-user")
    Call<LoginResponse> login(@Body Map<String, Object> body);
}


    // Alternative: If you have a PatientData model class
    // @POST("/predict")
    // Call<ApiResponse> predictDisease(@Body PatientData patientData);
