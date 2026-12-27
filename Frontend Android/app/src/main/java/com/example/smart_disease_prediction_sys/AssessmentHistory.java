package com.example.smart_disease_prediction_sys;

import com.google.gson.annotations.SerializedName;

public class AssessmentHistory {
    @SerializedName("assessment_id") public int id;
    @SerializedName("created_at") public String createdAt;
    @SerializedName("health_status") public String healthStatus;
    public ApiResponse predictions;
}
