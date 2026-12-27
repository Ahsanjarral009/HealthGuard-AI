package com.example.smart_disease_prediction_sys;

import android.os.Bundle;

import androidx.activity.EdgeToEdge;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

public class AssessmentActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_assessment);

        if (savedInstanceState == null) {
            androidx.fragment.app.Fragment first = new Step1BasicProfileFragment();
            if (getIntent().hasExtra("api_response")) {
                first = new ResultsFragment();
                Bundle args = new Bundle();
                args.putString("api_response", getIntent().getStringExtra("api_response"));
                args.putString("created_at", getIntent().getStringExtra("created_at"));
                first.setArguments(args);
            }
            getSupportFragmentManager()
                    .beginTransaction()
                    .replace(R.id.fragmentContainer, first)
                    .commit();
        }
    }
}
