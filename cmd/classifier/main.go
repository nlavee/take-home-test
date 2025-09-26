package main

import (
	"context"
	"database/sql"
	"log"
	"os"
	"os/signal"
	"time"

	"github.com/google/uuid"
	"github.com/jmoiron/sqlx"
	"github.com/sashabaranov/go-openai"
	"github.com/spf13/viper"
	"github.com/tryhavana/take-home-test/pkg/campaignthreads"
	"github.com/tryhavana/take-home-test/pkg/campaignthreads/generated"
	classificationGenerated "github.com/tryhavana/take-home-test/pkg/classifications/generated"
	"github.com/tryhavana/take-home-test/pkg/common"
	"github.com/tryhavana/take-home-test/pkg/db"
	"github.com/tryhavana/take-home-test/pkg/svc"
	"github.com/tryhavana/take-home-test/pkg/voiceclassifier"
)

// Overall notes:
// We should have some mock tests for the classifier logics to ensure that our code is working as expected.
// We should also have unit tests, and integration tests with a test db to ensure end to end functionality is working as expected.
func main() {
	log.Println("Starting voice classifier service...")
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// Load configuration
	viper.SetConfigName("config")
	viper.SetConfigType("yaml")
	viper.AddConfigPath(".")
	viper.SetDefault("db", "")
	if err := viper.ReadInConfig(); err != nil {
		log.Fatal(err)
	}
	viper.SetEnvPrefix("havana")
	viper.AutomaticEnv()

	// Initialize database
	pgdb, err := db.New(ctx)
	if err != nil {
		log.Fatal(err)
	}

	// Initialize OpenAI client
	openaiAPIKey := viper.GetString("openai_api_key")
	if openaiAPIKey == "" {
		log.Fatal("OpenAI API key not set. Set HAVANA_OPENAI_API_KEY environment variable")
	}
	openaiClient := openai.NewClient(openaiAPIKey)

	// Initialize service environment
	senv := &svc.Env{
		DB:           pgdb,
		OpenAIClient: openaiClient,
	}

	// Initialize voice classifier
	classifier := &voiceclassifier.Classifier{}

	// Start the periodic classification job
	// We shouldn't have a hardcoded number here. Instead, it should be a config option.
	// However, there's no way to tun process unclassified threads once for debugging since 
	// loop will always run. We can add a command line flag to allow --run-once for debugging.
	ticker := time.NewTicker(5 * time.Second)

	// Nit: This is to be safe but as of Go 1.23, the garbage collector can recover unreferenced
	// tickers, even if they haven't been stopped. This is still good practice though.
	defer ticker.Stop()

	log.Println("Voice classifier service started. Checking for unclassified voice calls every 5 seconds...")

	for {
		select {
		// Minor note: if we want to be able to gracefully shutdown and let existing threads finish processing,
		// I think we can use channel to signal processing is done, and then exit.
		case <-ctx.Done():
			log.Println("Shutting down voice classifier service...")
			return
		case <-ticker.C:
			if err := processUnclassifiedThreads(ctx, senv, classifier); err != nil {
				log.Printf("Error processing unclassified threads: %v", err)
			}
		}
	}
}

func processUnclassifiedThreads(ctx context.Context, senv *svc.Env, classifier voiceclassifier.ClassifierInterface) error {
	// Get campaign threads with voice_call_unclassified status
	campaignQueries := generated.New(senv.DB)
	// This call can potentially return a lot of threads. Consider paginating the results to avoid loading too many threads into 
	// memory all at once. We don't have a bound on transcript size per voice call, or the number of voice calls per thread, 
	// so we might end up OOMing if there are too many giant unprocessed threads.
	unclassifiedThreads, err := campaignQueries.ListThreadsByStatus(ctx, string(common.CampaignThreadStatusVoiceCallUnclassified))
	if err != nil {
		return err
	}

	if len(unclassifiedThreads) == 0 {
		return nil
	}

	log.Printf("Found %d unclassified threads to process", len(unclassifiedThreads))

	classificationQueries := classificationGenerated.New(senv.DB)

	// Concerns here:
	// What if we fail to process all threads in one go within 5 seconds? We might end up processing the same thread multiple times,
	// which is wasteful (waste of tokens).
	// We're processing threads one by one here. Simpler code, but might be very slow if there are a lot of unclassified threads.
	// For example, if each thread has 2 voice calls, and each classification takes 10 seconds:
	// 1 thread = 1 * 2 calls * 10 seconds = 20 seconds > 5 seconds ticker interval.
	// 10 threads = 10 * 2 calls * 10 seconds = 200 seconds, we're definitely falling behind the ticker.
	// We can either lock the threads from being pickuped again until we're done processing (lock the rows in DB), or have a status
	// indicating that thread is being processed, to avoid the same thread being processed multiple times. A worker pool model would 
	// be even better to improve throughput for unclassified threads.
	// On this note, we should also have some monitoring (e.g. telemetry go library) for processing time per thread (average, median,
	// 90th pecentile, 99th percentile, max, etc) to understand how long it takes to process each thread. This would help with observability and alerting if suddenly the time spikes.
	for _, thread := range unclassifiedThreads {
		if err := processThread(ctx, senv, classifier, classificationQueries, thread); err != nil {
			log.Printf("Error processing thread %s: %v", thread.ID, err)
		}
	}

	return nil
}

func processThread(ctx context.Context, senv *svc.Env, classifier voiceclassifier.ClassifierInterface, classificationQueries *classificationGenerated.Queries, thread generated.CampaignThread) error {
	// Get voice calls for this thread
	voiceCalls, err := classificationQueries.ListVoiceCallsForThread(ctx, thread.ID)
	if err != nil {
		return err
	}

	if len(voiceCalls) == 0 {
		log.Printf("No voice calls found for thread %s", thread.ID)
		return nil
	}

	log.Printf("Processing %d voice calls for thread %s", len(voiceCalls), thread.ID)

	// Process each voice call sequentially.
	// Since each voice call are classified independently, we can potentially parallelize this processing to 
	// cut down on processing time per thread. This seems like a good place to use sync.Waitgroup to manage go routines. 
	// Note that err needs to be handled properly since we currently just fail at first error. The fail-fast approach 
	// can be implemented using defer cancel() and communicate via channel.
	// Again, we should monitor processing time per voice calls to understand whether there's a shift in distribution over
	// time.
	// Example with go routines with errgroup:
	// g, gCtx := errgroup.WithContext(ctx)
	// for _, voiceCall := range voiceCalls {
	// 	vc := voiceCall
	// 	g.Go(func() error {
	// 		err:= classifyVoiceCall(gCtx, senv, classifier, classificationQueries, thread.ID, vc)
	// 		if err != nil {
	// 			log.Printf("Error classifying voice call %s: %v", vc.ID, err)
	// 		}
	// 		return err
	// 	})
	// }
	// if err := g.Wait(); err != nil {
	// 	log.Printf("Error processing voice calls for thread %s: %v", thread.ID, err)
	// 	return err
	// }

	for _, voiceCall := range voiceCalls {
		if err := classifyVoiceCall(ctx, senv, classifier, classificationQueries, thread.ID, voiceCall); err != nil {
			log.Printf("Error classifying voice call %s: %v", voiceCall.ID, err)
			return err
		}
	}

	// Update campaign thread status to classified
	if err := db.WithTx(ctx, senv.DB, func(tx *sqlx.Tx) error {
		return campaignthreads.UpdateStatus(ctx, senv, tx, thread.ID, common.CampaignThreadStatusVoiceCallClassified)
	}); err != nil {
		// Concerns here:
		// We're erroring out here without updating the status. This means we'll try to reprocess the same thread in the next tick.
		// However, what happens when there's something wrong with this particular thread that causes it to always fails? We'll end up 
		// trying to process the same thread indefinitely, which is very wasteful of our previous tokens.
		// Instead, we should introduce a "failed_process" status. If we hit an error, just set status to that to avoid reprocessing.
		// If we want to retry, we can add a column to count the number of retries, and only retry if the thread fails < N times.
		// We can also add a "last_failed_at" timestamp to know when the last failure happened.
		// This way, we can have a retry mechanism that retries only failed threads that haven't been retried in the last X 
		// minutes/hours. If we do retry mechanism, we should have this as a config option instead of hardcoding also.
		// This relies on business logic to handle crashes and long processing times. A more robust solution might be using a job queue 
		// system to manage running classification tasks.
		log.Printf("Error updating thread %s status to classified: %v", thread.ID, err)
		return err
	}

	log.Printf("Successfully classified thread %s", thread.ID)
	return nil
}

func classifyVoiceCall(ctx context.Context, senv *svc.Env, classifier voiceclassifier.ClassifierInterface, classificationQueries *classificationGenerated.Queries, threadID string, voiceCall classificationGenerated.VoiceCall) error {
	// Prepare classification parameters
	params := voiceclassifier.ClassifyParams{
		Transcript: voiceCall.Transcript,
		Timezone:   voiceCall.TimeZone,
		CalledAt:   voiceCall.CalledAt.Time,
	}

	// Classify the voice call
	result, err := classifier.Classify(ctx, senv, params)
	if err != nil {
		return err
	}

	// Convert timestamps to sql.NullTime
	var interestedTime sql.NullTime
	if result.InterestedTime != nil {
		interestedTime = sql.NullTime{Time: *result.InterestedTime, Valid: true}
	}

	var callBackTime sql.NullTime
	if result.CallBackTime != nil {
		callBackTime = sql.NullTime{Time: *result.CallBackTime, Valid: true}
	}

	// Insert classification result
	// Given that a thread can have multiple voice calls, we might end up having multiple classifications for the same thread.
	// An example would be: we have first call, user wants a call back, then we call back, and then user is interested.
	// This might be fine is we assume that update_time in classifications table can reliably tell us which classification is the latest. This would be challenged if we end up processing calls in parallel (out of order) to speed up processsing time.
	// Consider attaching call ID to the classiciation to make it more explicit which classication belongs to which call, or copy 
	// the voice call timestamp to the classification table if we don't need to link back to actual call. Keeping ID is preferable
	// for debugging from voice call transcript to classification.
	classificationID := uuid.New().String()
	if err := classificationQueries.InsertClassification(ctx, classificationGenerated.InsertClassificationParams{
		ID:               classificationID,
		CampaignThreadID: threadID,
		Intent:           string(result.Intent),
		InterestedTime:   interestedTime,
		CallBackTime:     callBackTime,
	}); err != nil {
		return err
	}

	log.Printf("Successfully classified voice call %s with intent %s", voiceCall.ID, result.Intent)
	return nil
}
