include { findArgumentSchema } from "${meta.resources_dir}/helper.nf"
import groovy.json.JsonSlurper

workflow auto {
  findStates(params, meta.config)
    | meta.workflow.run(
      auto: [publish: "state"]
    )
}

workflow run_wf {
  take:
  input_ch

  main:
  output_ch = input_ch

    | map { id, state ->
      [id, state + [_meta: [join_id: id]]]
    }

    | check_dataset_with_schema.run(
      fromState: { id, state ->
        def schema = findArgumentSchema(meta.config, "input")
        def schemaYaml = tempFile("schema.yaml")
        writeYaml(schema, schemaYaml)
        [
          "input": state.input,
          "schema": schemaYaml
        ]
      },
      toState: { id, output, state ->
        def checks = readYaml(output.output)
        state + [
          "dataset": checks["exit_code"] == 0 ? state.input : null,
        ]
      }
    )

    | filter { id, state ->
      state.dataset != null
    }

    | extract_uns_metadata.run(
      fromState: [input: "dataset"],
      toState: { id, output, state ->
        state + [
          dataset_uns: readYaml(output.output).uns
        ]
      }
    )

    // Fan each study Common Dataset out into one `(train, test, solution)` state per query
    | flatMap { id, state ->
      def queries = new JsonSlurper().parseText(state.dataset_uns.queries_json as String)
      def allowed = state.queries_include ? (state.queries_include as Set) : null
      queries
        .findAll { q -> allowed == null || allowed.contains(q.query_id) }
        .collect { q ->
          def qid = q.query_id as String
          [id + "__" + qid, state + [query_id: qid]]
        }
    }

    | process_dataset.run(
      fromState: [
        input: "dataset",
        query_id: "query_id"
      ],
      toState: [
        output_train: "output_train",
        output_test: "output_test",
        output_solution: "output_solution"
      ]
    )

    | setState(["output_train", "output_test", "output_solution", "_meta"])

  emit:
  output_ch
}
