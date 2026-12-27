package com.example.smart_disease_prediction_sys;

import android.content.Context;
import java.util.concurrent.TimeUnit;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import retrofit2.Retrofit;
import retrofit2.converter.gson.GsonConverterFactory;

public final class ApiClient {
    private ApiClient() {}

    public static ApiService create(Context context) {
        Context app = context.getApplicationContext();
        OkHttpClient client = new OkHttpClient.Builder()
                .connectTimeout(15, TimeUnit.SECONDS)
                .readTimeout(60, TimeUnit.SECONDS)
                .addInterceptor(chain -> {
                    String token = app.getSharedPreferences("UserPrefs", Context.MODE_PRIVATE)
                            .getString("TOKEN", "");
                    Request.Builder request = chain.request().newBuilder();
                    if (!token.isEmpty()) request.header("Authorization", "Bearer " + token);
                    return chain.proceed(request.build());
                }).build();
        return new Retrofit.Builder().baseUrl(BuildConfig.API_BASE_URL).client(client)
                .addConverterFactory(GsonConverterFactory.create()).build().create(ApiService.class);
    }
}
